"""Local entity recognition and request-scoped pseudonyms."""

import re
import secrets
from collections.abc import Callable
from datetime import date

# Capture complete values, leaving context labels outside the replacement.
_KEY = (
    r"(?:sk[-_](?:proj-|ant-)?|gsk_|gh[pousr]_|github_pat_|AIza|AKIA|xox[baprs]-)"
    r"[\w-]{8,}"
)
_LABEL = r"(?:api[ _-]?key|access[ _-]?token|bearer|clave[ ]+api)"
_DOC = r"(?:dni|ssn|c[.]?i[.]?|c[eé]dula(?: de identidad)?)"
_PERSON = r"(?:my name is|me llamo|mi nombre es|full name|nombre completo|(?:name|nombre)(?=:))"
_NAME = r"[A-ZÁÉÍÓÚÑÜ][a-záéíóúñü]{1,40}(?:[-'][A-ZÁÉÍÓÚÑÜ][a-záéíóúñü]+)?"
_SEP = r"""["']?[ \t]{0,8}[:=#-]?[ \t]{0,8}["']?"""
# Match credentials first, even when a value also resembles a phone or email.
_ENTITIES = re.compile(
    rf"(?P<KEY>{_KEY})"
    rf"|(?i:\b{_LABEL}\b){_SEP}(?P<TOKEN>[A-Za-z0-9_./+=-]{{8,}})"
    rf"|(?i:\b{_DOC}\b){_SEP}(?P<ID>\d{{6,10}}[A-Za-z]?)\b"
    rf"|(?i:\b{_PERSON}\b){_SEP}(?P<PERSON>{_NAME}(?: +{_NAME}){{0,3}})\b"
    r"|(?<![\w.%+-])(?P<EMAIL>[\w.%+-]+@(?:[\w-]{1,63}\.){1,10}[a-zA-Z]{2,63})"
    r"|(?<!\d)(?P<SSN>\d{3}[- ]\d{2}[- ]\d{4})(?!\d)"
    r"|(?<!\w)(?P<DNI>\d{8}[A-Za-z])\b"
    r"|(?<!\d)(?P<CARD>(?:\d[ -]?){12,18}\d)(?!\d)"
    r"|(?<!\w)(?P<PHONE>(?:\+\d{1,3}[ .-]?)?(?:\(\d{2,4}\)[ .-]?)?"
    r"\d(?:[ .-]?\d){6,11})(?!\w)"
)
_MARKER = re.compile(r"\[\[PII_([a-f0-9]{32})_(\d+)\]\]")
_CONTACTS = frozenset({"EMAIL", "PHONE", "PERSON"})
SECRET_FIELDS = frozenset({"api_key", "apikey", "access_token", "authorization"})
# A horizontal space can be internal to a number, a contextual entity or its label.
_CONTEXT = re.compile(
    rf"(?i:\b(?:{_LABEL}|api|access|clave|{_DOC}|{_PERSON}|my|me|mi|full|nombre)\b)"
)
_BOUNDARY = re.compile(r"(?<=[^\d()+. \t-])[ \t]+")


def safe_cut(text: str) -> int:
    """Keep the ambiguous final token, including multi-word numbers and labels."""
    start = text.rfind("\n") + 1
    # No contextual recognizer spans more than eight word boundaries. An
    # introductory "my" must not stall the rest of a long paragraph.
    words = text[start:].rsplit(maxsplit=9)
    window = start + len(words[0]) if len(words) == 10 else start
    context = _CONTEXT.search(text, window)
    stop = context.start() if context else len(text)
    cut = start
    for boundary in _BOUNDARY.finditer(text, start, stop):
        cut = boundary.end()
    return cut


def _replace(text: str, replace: Callable[[str, str], str]) -> str:
    def entity(match: re.Match[str]) -> str:
        kind = match.lastgroup
        assert kind is not None
        value = match[kind]
        if kind == "PHONE" and re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
            try:
                date.fromisoformat(value)
            except ValueError:
                return replace(kind, value)
            return value
        if kind == "TOKEN":
            kind = "KEY"
        if kind == "PHONE" and value.isdigit() and len(value) in {8, 9}:
            kind = "ID"
        prefix = match[0][: -len(value)]
        return prefix + replace(kind, value)

    return _ENTITIES.sub(entity, text)


class Privacy:
    """No state is shared between calls, including concurrent calls on one pool."""

    def __init__(self, restore: bool) -> None:
        self._nonce = secrets.token_hex(16)
        self._restore = restore
        self._markers: dict[tuple[str, str, bool], str] = {}
        self._outputs: dict[str, str] = {}

    def _token(self, kind: str, value: str, allow_restore: bool) -> str:
        restorable = self._restore and allow_restore and kind in _CONTACTS
        key = kind, value, restorable
        if key not in self._markers:
            marker = f"[[PII_{self._nonce}_{len(self._markers)}]]"
            self._markers[key] = marker
            self._outputs[marker] = value if restorable else f"[REDACTED_{kind}]"
        return self._markers[key]

    @property
    def has_entities(self) -> bool:
        return bool(self._markers)

    def mask(self, text: str, *, allow_restore: bool = True) -> str:
        return _replace(text, lambda kind, value: self._token(kind, value, allow_restore))

    def mask_key(self, value: str) -> str:
        return self._token("KEY", value, False)

    def output(self, text: str, *, allow_restore: bool = False) -> str:
        # Process raw generated text separately so digits in a marker cannot be reclassified.
        parts: list[str] = []
        start = 0
        for match in _MARKER.finditer(text):
            parts.append(self._redact(text[start : match.start()]))
            replacement = self._outputs.get(match[0]) if allow_restore else None
            parts.append(replacement or "[REDACTED]")
            start = match.end()
        parts.append(self._redact(text[start:]))
        return "".join(parts)

    @staticmethod
    def _redact(text: str) -> str:
        return _replace(text, lambda kind, _: f"[REDACTED_{kind}]")
