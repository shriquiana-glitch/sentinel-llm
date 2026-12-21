import hmac
import secrets

from sentinel_llm.application.chat import GatewayError
from sentinel_llm.domain.finops import Budget, Key, Principal, signature
from sentinel_llm.infrastructure.settings import Settings


class Authenticator:
    def __init__(self, settings: Settings) -> None:
        self.secret = settings.auth_secret
        self.strict = settings.auth_required
        self.keys = {
            key.digest: Principal(key.tenant, name, settings.tenants[key.tenant], key)
            for name, key in settings.api_keys.items()
            if key.enabled and settings.tenants[key.tenant].enabled
        }

    def authenticate(self, values: list[str]) -> Principal:
        if not self.strict:
            return Principal("local", "local", Budget(), Budget(), False)
        if len(values) == 1:
            scheme, _, token = values[0].partition(" ")
            if (
                scheme.lower() == "bearer"
                and token
                and token.isascii()
                and not any(char.isspace() for char in token)
            ):
                digest = signature(token, self.secret)
                user = self.keys.get(digest)
                if (
                    user is not None
                    and isinstance(user.key_policy, Key)
                    and hmac.compare_digest(digest, user.key_policy.digest)
                ):
                    return user
        raise GatewayError(401, "invalid_api_key", "A valid Bearer token is required.")


def issue() -> None:
    """Print a newly generated secret once. Only the digest belongs in configuration."""
    settings = Settings()
    if len(settings.auth_secret.get_secret_value()) < 32:
        raise SystemExit("Set SENTINEL_AUTH_SECRET to a random secret of at least 32 characters.")
    token = "sntl_" + secrets.token_urlsafe(32)
    print("Bearer", token)
    print("HMAC-SHA256", signature(token, settings.auth_secret))


if __name__ == "__main__":
    issue()
