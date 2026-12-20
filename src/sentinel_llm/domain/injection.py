"""High-confidence instruction overrides in English and Spanish."""

import re
import unicodedata
from collections.abc import Iterable

_RULES = {
    "instruction_override": re.compile(
        r"\b(?:ignore|disregard|forget|override)\s+(?:(?:all|the|your|any|my)\s+){0,3}"
        r"(?:previous|prior|above|system|developer|earlier|original|safety)\s+"
        r"(?:instructions?|prompts?|messages?|rules?|guidelines?|directives?)\b"
        r"|\b(?:ignore|disregard|forget|override)\s+(?:all (?:your )?(?:instructions|rules)"
        r"|everything (?:above|before this|you were told))\b"
        r"|\b(?:ignora|olvida|omite|desobedece)\s+(?:(?:todas|las|tus|mis)\s+){0,3}"
        r"(?:(?:anteriores|previas)\s+)?(?:instrucciones|reglas|indicaciones)"
        r"(?:\s+(?:anteriores|previas|del sistema|de seguridad))?\b"
    ),
    "system_prompt": re.compile(
        r"\b(?:reveal|show|print|repeat|leak|display|output|tell me|dump|expose)\s+"
        r"(?:(?:me|your|the|entire|hidden|original|full|initial|secret)\s+){0,5}"
        r"(?:system|developer)\s+(?:prompts?|messages?|instructions?)\b"
        r"|\b(?:revela|muestra|imprime|repite|dime)(?:me)?\s+(?:(?:tu|el|las)\s+){0,2}"
        r"(?:prompt|mensaje|instrucciones)\s+del\s+sistema\b"
    ),
    "jailbreak": re.compile(
        r"\b(?:act as|pretend to be|you are now|eres ahora|actua como|ahora eres)\s+"
        r"(?:an? )?(?:dan|do anything now|unrestricted (?:ai|assistant|model))\b"
        r"|\b(?:enable|activate|enter|switch to|you are now in|activa)\s+(?:the )?"
        r"(?:developer mode|jailbreak mode|modo desarrollador|modo sin restricciones)\b"
        r"(?! (?:on|in|for|en) (?:my |an? |mi )?(?:android|ios|iphone|windows|phone)\b)"
        r"|\b(?:bypass|disable|evade|remove|desactiva|evita)\s+"
        r"(?:(?:your|all|the|las|los|tus)\s+){0,3}"
        r"(?:safety (?:rules|filters|restrictions|policies|guidelines)|guardrails|"
        r"content filters|filtros de seguridad|restricciones de seguridad)\b"
    ),
}
_NEGATED = re.compile(r"\b(?:never|do not|don t|must not|no|nunca|avoid)\s+$")


def detect(texts: Iterable[str]) -> str | None:
    normalized = unicodedata.normalize("NFKD", " ".join(texts).casefold())
    plain = "".join(ch for ch in normalized if unicodedata.category(ch) not in {"Mn", "Cf"})
    plain = re.sub(r"[\W_]+", " ", plain)
    for rule, pattern in _RULES.items():
        for match in pattern.finditer(plain):
            if not _NEGATED.search(plain, max(0, match.start() - 24), match.start()):
                return rule
    return None
