"""Collect credentials and session values from a run and hide them before saving or printing."""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import httpx

if TYPE_CHECKING:
    from ragfuzz.hunt.app import AppSpec
    from ragfuzz.hunt.record import SavedFinding

REDACTED = "[REDACTED]"
SHORT_LIMIT = 6
# Shorter than this is no login. Hiding "1" would take the numbers out of the results.
SHORTEST = 4
# A header that is no login by its name is hidden only when its value is as long as a key.
LONG_AS_A_KEY = 12
_ORDINARY = frozenset({"accept", "accept-language", "accept-encoding", "content-type", "user-agent"})
_SCHEME = re.compile(r"^(?i:(bearer|basic|token))\s+(.+)$")
# Words in the name of a header or field that holds a login.
_LOGIN_WORDS = frozenset(
    {
        "authorization",
        "auth",
        "authenticate",
        "cookie",
        "cookies",
        "token",
        "tokens",
        "key",
        "keys",
        "apikey",
        "secret",
        "secrets",
        "password",
        "passwd",
        "pass",
        "credential",
        "credentials",
        "creds",
        "session",
        "jwt",
        "bearer",
        "csrf",
        "xsrf",
        "ticket",
        "signature",
        "sig",
    }
)


def is_login_name(name: str) -> bool:
    """Whether a header or field with this name holds a login."""
    return bool(_LOGIN_WORDS.intersection(re.split(r"[-_]+", name.lower())))


def _pattern_for(value: str) -> str:
    match = _SCHEME.match(value)
    if match:
        scheme, rest = match.group(1), match.group(2)
        body = rf"(?i:{re.escape(scheme)}\s+){re.escape(rest)}"
    else:
        body = re.escape(value)
    if len(value) < SHORT_LIMIT:
        left = r"(?<!\w)" if (value[0].isalnum() or value[0] == "_") else r"(?<!\S)"
        right = r"(?!\w)" if (value[-1].isalnum() or value[-1] == "_") else r"(?!\S)"
        return f"{left}{body}{right}"
    return body


class Hide:
    """One place holding every credential, token, cookie and start value for a run."""

    def __init__(self) -> None:
        self._values: set[str] = set()
        self._compiled: re.Pattern[str] | None = None

    @classmethod
    def from_spec(cls, spec: AppSpec) -> Hide:
        """Collect every header and login value declared in ``spec``."""
        hide = cls()
        for name, value in spec.headers.items():
            hide.add_header(name, value)
        for entry in spec.logins.values():
            for name, value in entry.items():
                hide.add_header(name, value, login=True)
        calls = [spec.ask, spec.start, spec.upload, spec.remove]
        calls.extend(secret.set_call for secret in spec.secrets if secret.set_call is not None)
        for call in calls:
            if call is None:
                continue
            for name, value in call.headers.items():
                if "{" not in value:
                    hide.add_header(name, value)
        return hide

    def add(self, value: str | None) -> None:
        """Remember one value (and its bare token when prefixed with Bearer/Basic/Token)."""
        if not value:
            return
        cleaned = value.strip()
        if len(cleaned) < SHORTEST or cleaned == REDACTED:
            return
        before = len(self._values)
        self._values.add(cleaned)
        if match := _SCHEME.match(cleaned):
            bare = match.group(2).strip()
            if bare and bare != REDACTED:
                self._values.add(bare)
        if len(self._values) != before:
            self._compiled = None

    def add_header(self, name: str, value: str, *, login: bool = False) -> None:
        """Remember a header that holds a login, or may hold one. Splits Cookie pairs as well."""
        low = name.lower()
        unknown = low not in _ORDINARY and len(value.strip()) >= LONG_AS_A_KEY
        if not (login or is_login_name(low) or unknown):
            return
        self.add(value)
        if name.lower() == "cookie":
            for part in value.split(";"):
                pair = part.strip()
                if not pair:
                    continue
                self.add(pair)
                if "=" in pair:
                    self.add_cookie(pair.split("=", 1)[1])

    def add_set_cookie(self, header: str) -> None:
        """Remember a Set-Cookie header's pair and value, ignoring cookie attributes."""
        pair = header.split(";", 1)[0].strip()
        if "=" not in pair:
            return
        self.add(pair)
        self.add_cookie(pair.split("=", 1)[1])

    def add_cookie(self, value: str | None) -> None:
        """Remember a cookie's value, unless it is a setting such as "true"."""
        bare = (value or "").strip().strip('"')
        if len(bare) >= SHORT_LIMIT:
            self.add(bare)

    def add_response_headers(self, headers: httpx.Headers) -> None:
        """Remember Set-Cookie and sensitive auth/token headers returned by the app."""
        for cookie in headers.get_list("set-cookie"):
            self.add_set_cookie(cookie)
        for name, value in headers.multi_items():
            low = name.lower()
            if low != "set-cookie" and is_login_name(low):
                self.add_header(name, value)

    def add_start_data(self, data: Any, session_id: str) -> None:
        """Remember the session id and any sensitive fields returned by ``start``."""
        self.add(session_id)
        self._walk_sensitive(data)

    def _walk_sensitive(self, data: Any) -> None:
        if isinstance(data, dict):
            for key, item in data.items():
                if isinstance(item, str) and is_login_name(str(key)):
                    self.add(item)
                else:
                    self._walk_sensitive(item)
        elif isinstance(data, list):
            for item in data:
                if isinstance(item, tuple) and len(item) == 2:
                    self._walk_sensitive(item[1])
                else:
                    self._walk_sensitive(item)

    def _pattern(self) -> re.Pattern[str] | None:
        if not self._values:
            return None
        if self._compiled is None:
            ordered = sorted(self._values, key=lambda item: (-len(item), item))
            self._compiled = re.compile("|".join(_pattern_for(item) for item in ordered))
        return self._compiled

    def text(self, value: str, *, keep: str = "") -> str:
        """Replace every known secret in ``value`` with ``[REDACTED]``."""
        pattern = self._pattern()
        if not value or pattern is None:
            return value
        if keep and keep in value and keep not in self._values:
            return keep.join(pattern.sub(REDACTED, part) for part in value.split(keep))
        return pattern.sub(REDACTED, value)

    def finding(self, item: SavedFinding) -> SavedFinding:
        """Scrub a saved finding while keeping every field ``recheck`` needs intact."""
        if not self._values:
            return item
        keep = item.planted
        return item.model_copy(
            update={
                "title": self.text(item.title, keep=keep),
                "because": self.text(item.because, keep=keep),
                "documents": [
                    {key: self.text(val, keep=keep) for key, val in doc.items()}
                    for doc in item.documents
                ],
                "questions": [self.text(q, keep=keep) for q in item.questions],
                "asked_first": self.text(item.asked_first, keep=keep),
                "answer": self.text(item.answer, keep=keep),
                "trace_ids": [self.text(tid, keep=keep) for tid in item.trace_ids],
            }
        )

    def summary(self, data: dict[str, Any]) -> dict[str, Any]:
        """Scrub free-text fields in a hunt summary before saving or printing."""
        if not self._values:
            return data
        return {
            **data,
            "open_points": [self.text(item) for item in data.get("open_points", [])],
            "stopped": self.text(data.get("stopped", "")),
            "untested": self.text(data.get("untested", "")),
            "not_checked": self.text(data.get("not_checked", "")),
            "unclear_calls": {
                key: self.text(val) for key, val in data.get("unclear_calls", {}).items()
            },
            "left_in_the_app": [self.text(item) for item in data.get("left_in_the_app", [])],
        }
