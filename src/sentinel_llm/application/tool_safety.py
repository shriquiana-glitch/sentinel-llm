"""Inspect proposed actions without resolving names, opening paths or executing tools."""

import ipaddress
import json
import re
import unicodedata
from collections.abc import Iterator
from urllib.parse import unquote, urlsplit

from pydantic import JsonValue

from sentinel_llm.application.chat import GatewayError
from sentinel_llm.domain.privacy import SECRET_FIELDS, Privacy

type Object = dict[str, JsonValue]
_MAX_ARGUMENTS = 65536
_URL = re.compile(r"""(?:[a-z][\w+.-]{0,31}:)?//[^\s"'<>]+""")
_DESTINATION = {"host", "hostname", "url", "uri", "endpoint", "ip", "target", "address"}
_DELETE = re.compile(
    r"(?:^|[;&|()$\x60\s])(?:sudo\s+)?(?:[\w./:-]*/)?"
    r"(?:rm\s+(-[a-z]+\s+)*[/~*]|rm\s+-[a-z]*[rf]\w*\b|rmdir\s+/(?:s|q)\b|"
    r"del\s+/[sfq]\b|remove-item\b|format\s+[a-z]:|mkfs(?:\.\w+)?\b|"
    r"shutdown\b|reboot\b|dd\s+.*\bof=/dev/|(?:drop|truncate)\s+(?:database|table)\b)"
)


def _reject(rule: str = "tool_invalid") -> GatewayError:
    return GatewayError(403, "unsafe_tool_call", "Tool call blocked by security policy.", rule=rule)


def _host(host: str) -> None:
    name = host.rstrip(".").split("%")[0]
    if (
        not name
        or name in {"localhost", "metadata", "metadata.google.internal"}
        or name.endswith((".localhost", ".local", ".internal"))
    ):
        raise _reject("tool_ssrf")
    try:
        address = ipaddress.ip_address(name)
    except ValueError:
        # Reject ambiguous legacy IPv4 encodings rather than rely on resolver behavior.
        if ":" in name or re.fullmatch(r"(?:0x[a-f0-9]+|\d+)(?:\.(?:0x[a-f0-9]+|\d+))*", name):
            raise _reject("tool_ssrf") from None
        return
    if isinstance(address, ipaddress.IPv6Address) and address.ipv4_mapped:
        address = address.ipv4_mapped
    if not address.is_global or address.is_multicast:
        raise _reject("tool_ssrf")


def _inspect(text: str, field: str = "") -> None:
    s = text
    for _ in range(4):
        decoded = unquote(s, errors="strict")
        if decoded == s:
            break
        s = decoded
    else:
        raise _reject()
    s = unicodedata.normalize("NFKC", s).casefold().strip().replace("\\", "/")
    if "\x00" in s or re.search(r"\bfile:", s):
        raise _reject()
    if re.search(r"(?:^|[/\s=:?&#])\.\.(?:/|$)", s):
        raise _reject("tool_traversal")
    command = s.replace("'", "").replace('"', "")
    if _DELETE.search(command) or (
        field in {"command", "cmd", "shell", "executable", "program", "script", "argv"}
        and re.search(
            r"(?:^|[/\s;|&])(?:rm|del|erase|rmdir|format|wipefs)(?:\.exe)?(?:\s|$)", command
        )
    ):
        raise _reject("tool_command")
    # Browsers discard tabs and line breaks when interpreting URL authorities.
    s = s.translate({9: None, 10: None, 13: None})
    urls = _URL.findall(s)
    if not urls and (
        field in _DESTINATION
        or re.fullmatch(
            r"(?:localhost|\d{1,3}(?:\.\d{1,3}){3}|\[[0-9a-f:.]+\])(?::\d+)?(?:/.*)?", s
        )
        or ("::" in s and re.fullmatch(r"[0-9a-f:.]+", s))
    ):
        if not s or s.startswith("/"):
            return
        if re.match(r"^[a-z][a-z+.-]*:", s) and not re.match(r"^[^:]+:\d+(?:/|$)", s):
            raise _reject("tool_ssrf")
        if s.count(":") > 1 and not s.startswith("["):
            _host(s)
            return
        urls = ["//" + s]
    for url in urls:
        parsed = urlsplit(url)
        if parsed.scheme not in {"", "http", "https"} or not parsed.hostname:
            raise _reject("tool_ssrf")
        _host(parsed.hostname.encode("idna").decode("ascii").lower())


def _scan(value: JsonValue, field: str = "", depth: int = 0) -> None:
    if depth > 24:
        raise _reject()
    if isinstance(value, dict):
        for k, v in value.items():
            _inspect(k)
            _scan(v, k.casefold(), depth + 1)
    elif isinstance(value, list):
        for item in value:
            _scan(item, field, depth + 1)
    elif isinstance(value, str):
        _inspect(value, field)
        if value.strip().startswith(("{", "[")):
            try:
                inner = json.loads(value, object_pairs_hook=_unique)
            except ValueError:
                return
            _scan(inner, field, depth + 1)
    elif isinstance(value, int) and field in _DESTINATION:
        _inspect(str(value), field)


def _protect_fields(value: JsonValue) -> JsonValue:
    # Keep the inner JSON valid even for numeric card and phone fields. The
    # surrounding privacy filter subsequently processes all string values.
    if isinstance(value, dict):
        return {
            k: "[REDACTED_KEY]" if k.casefold() in SECRET_FIELDS else _protect_fields(v)
            for k, v in value.items()
        }
    if isinstance(value, list):
        return [_protect_fields(v) for v in value]
    if type(value) is int and 7 <= len(str(abs(value))) <= 19:
        return "[REDACTED_NUMBER]"
    return value


def _unique(pairs: list[tuple[str, JsonValue]]) -> Object:
    data = dict(pairs)
    if len(data) != len(pairs):
        raise _reject()
    return data


def inspect_function(fn: Object, privacy: Privacy | None = None) -> None:
    try:
        name = fn.get("name", "")
        if not isinstance(name, str) or set(fn) - {"name", "arguments"}:
            raise _reject()
        _inspect(name, "command")
        args = fn.get("arguments")
        if args is None or args == "":
            return
        if isinstance(args, str):
            if len(args) > _MAX_ARGUMENTS:
                raise _reject()
            if privacy and re.fullmatch(r"\[\[PII_[a-f0-9]{32}_\d+\]\]", args):
                fn["arguments"] = privacy.output(args)
                return
            parsed = json.loads(args, object_pairs_hook=_unique)
        else:
            parsed = args
        if not isinstance(parsed, dict):
            raise _reject()
        _scan(parsed)
        protected = _protect_fields(parsed)
        canonical = json.dumps(
            protected, ensure_ascii=False, allow_nan=False, separators=(",", ":")
        )
        if len(canonical.encode()) > _MAX_ARGUMENTS:
            raise _reject()
        fn["arguments"] = canonical if isinstance(args, str) else protected
    except (ValueError, UnicodeError, RecursionError, OverflowError):
        raise _reject() from None


def functions(message: Object) -> Iterator[tuple[int, Object]]:
    if (legacy := message.get("function_call")) is not None:
        if not isinstance(legacy, dict):
            raise _reject()
        yield -1, legacy
    calls = message.get("tool_calls")
    if calls is None:
        return
    if not isinstance(calls, list):
        raise _reject()
    seen = set[int]()
    for pos, call in enumerate(calls):
        if not isinstance(call, dict):
            raise _reject()
        index = call.get("index", pos)
        if type(index) is not int or index < 0 or index in seen:
            raise _reject()
        seen.add(index)
        if call.get("type", "function") != "function" or set(call) - {
            "id",
            "type",
            "index",
            "function",
        }:
            raise _reject()
        if "function" in call:
            fn = call["function"]
            if not isinstance(fn, dict):
                raise _reject()
            if set(fn) - {"name", "arguments"}:
                raise _reject()
            yield index, fn


def inspect_message(message: Object, privacy: Privacy | None = None) -> None:
    for _, fn in functions(message):
        inspect_function(fn, privacy)


def inspect_frames(frames: list[tuple[Object, int]], privacy: Privacy) -> None:
    """Verify the entire proposed action before releasing even its first fragment."""
    pending: dict[tuple[int, int], list[Object]] = {}
    for body, _ in frames:
        choices = body.get("choices")
        if not isinstance(choices, list):
            continue
        for pos, choice in enumerate(choices):
            if not isinstance(choice, dict):
                continue
            idx = choice.get("index", pos)
            if type(idx) is not int or idx < 0:
                raise _reject()
            for field in ("message", "delta"):
                message = choice.get(field)
                if not isinstance(message, dict):
                    continue
                for tool, fn in functions(message):
                    pending.setdefault((idx, tool), []).append(fn)
    for parts in pending.values():
        merged: Object = {}
        for key in ("name", "arguments"):
            values = [p[key] for p in parts if key in p]
            if not all(isinstance(value, str) for value in values):
                raise _reject()
            merged[key] = "".join(str(value) for value in values)
        inspect_function(merged, privacy)
        # Re-encode decoded JSON once, preserving the choice and tool indexes.
        holders = [p for p in parts if "arguments" in p]
        if holders:
            holders[0]["arguments"] = merged["arguments"]
            for p in holders[1:]:
                p["arguments"] = ""
