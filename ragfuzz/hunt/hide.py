"""What is a login, and how it is kept out of everything that gets saved or printed."""

from __future__ import annotations

import base64
import html
import json
import re
from collections.abc import Iterator
from itertools import pairwise
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, unquote, urlsplit

import httpx

if TYPE_CHECKING:
    from ragfuzz.hunt.app import AppSpec, Call
    from ragfuzz.hunt.record import SavedFinding

REDACTED = "[REDACTED]"
# A value shorter than this is hidden only where it stands as a word of its own.
SHORT_LIMIT = 6
# Shorter than this is no login. Hiding "1" would take the numbers out of the results.
SHORTEST = 4
# As long as a key. A value whose name says nothing has to be this long to be taken for one.
LONG_AS_A_KEY = 12
# Headers that hold no login. All others in ``headers`` are the owner's own.
HARMLESS = frozenset(
    {
        "accept",
        "accept-charset",
        "accept-encoding",
        "accept-language",
        "cache-control",
        "content-type",
        "origin",
        "user-agent",
        "x-requested-with",
        "x-tenant",
        "x-tenant-id",
    }
)
# A word in a name that says "login", also when it is written together, as in "authtoken".
_NEXT_TO_IT = "access|api|app|client|id|my|refresh|user|x"
_LOGIN_WORD = re.compile(
    rf"(?:{_NEXT_TO_IT})*"
    r"(?:auth|authorization|bearer|cookies?|credentials?|creds|csrf|jwt|key|otp|pass|passcode"
    r"|passphrase|passwd|password|pin|pwd|secret|session|sid|sig|signature|ticket|token|xsrf)"
    rf"(?:{_NEXT_TO_IT}|key|pass|secret|token)*"
)
_WORD = re.compile(r"[A-Za-z]?[a-z]{0,14}|[A-Z]{1,7}")
_WORDS = re.compile(r"[A-Za-z]+(?:[ _-]+[A-Za-z]+)*")
_PLACEHOLDER = re.compile(r"\{\w+\}")
# A cookie that is a setting, such as "lang=en".
_SETTING = re.compile(r"([A-Za-z_][\w.-]{0,40})=[a-z]{1,14}")
# Fields whose value is the name of something public. "Llama-3.1-8B-Instruct" looks like a key.
_PUBLIC_NAMES = frozenset({"model", "model_name", "model_id", "engine", "deployment"})
# A value that is filled in for each user, with nothing beside it but a scheme, the name of a cookie
# or a plain word: "Bearer {user}", "sid={session}", "chat-{session}".
_FILLED_IN = re.compile(
    r"(?:(?i:basic|bearer|digest|token|jwt|api-?key) )?(?:[A-Za-z_][\w.-]{0,40}=)?\"?"
    r"(?:[a-z]{1,14}[-_:./])?\{(?:question|user|session)\}"
    r"(?:[-_:./]?\{(?:question|user|session)\})*\"?"
)


def is_login_name(name: str) -> bool:
    """Whether a header or field with this name holds a login."""
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", name).lower()
    return any(map(_LOGIN_WORD.fullmatch, re.split(r"[^a-z]+", words)))


def _looks_random(text: str) -> bool:
    """Whether letters and digits alternate as in a key. "handbook-2026-v2" does not."""
    if re.search(r"\s", text) or not re.search(r"\d", text):
        return False
    kinds = [(ch.isdigit(), ch.isupper()) for ch in text if ch.isalnum()]
    return len(kinds) >= LONG_AS_A_KEY and sum(a != b for a, b in pairwise(kinds)) >= 4


def is_filled_in(value: str) -> bool:
    """Whether a value is filled in for each user, with no more beside it than "lang=en"."""
    parts = [part.strip() for part in re.split("[;,]", value) if part.strip()]
    fixed = [part for part in parts if not _FILLED_IN.fullmatch(part)]
    settings = [found for part in fixed if (found := _SETTING.fullmatch(part))]
    if len(fixed) == len(parts) or len(settings) < len(fixed) or _has_random(value):
        return False
    return not any(is_login_name(found.group(1)) for found in settings)


def _has_random(value: str) -> bool:
    return any(_looks_random(part) for part in _PLACEHOLDER.split(value))


def may_be_login(name: str, value: str) -> bool:
    """Whether a fixed value in a call can be somebody's login, by its name or by its looks."""
    if _has_random(value) and name.lower() not in _PUBLIC_NAMES:
        return True
    if not is_login_name(name) or is_filled_in(value):
        return False
    return len(value) >= SHORTEST and not _WORD.fullmatch(value)


def values_in_url(url: str) -> Iterator[tuple[str, str]]:
    """Every value in an address or a path, with its name. Steps of a path have none."""
    parts = urlsplit(url)
    yield from (("", unquote(step)) for step in parts.path.split("/"))
    for name, value in parse_qsl(parts.query, keep_blank_values=True):
        yield (name, value) if value else ("", name)


def named_values(call: Call) -> Iterator[tuple[str, str]]:
    """Every value in the path and the body of a call, with its name."""
    yield from values_in_url(call.path)
    yield from _named(call.body)


def _named(data: Any, name: str = "") -> Iterator[tuple[str, str]]:
    if isinstance(data, dict):
        for key, item in data.items():
            yield from _named(item, str(key))
    elif isinstance(data, list | tuple):
        for item in data:
            yield from _named(item, name)
    elif isinstance(data, str) or (type(data) is int and data >= 10 ** (SHORT_LIMIT - 1)):
        yield name, str(data)  # a small number is a limit or a count


def _forms(value: str) -> Iterator[str]:
    """A login as it is, without the "Bearer" before it, and what a Basic login says."""
    yield value
    # The key in "Token token=KEY" and in "name:KEY".
    if (named := re.fullmatch(r"[\w. -]{1,40}[=:]\s*\"?([^\s\"]+)\"?", value)) and len(
        named.group(1)
    ) >= SHORT_LIMIT:
        yield named.group(1)
    if with_scheme := re.fullmatch(r"([A-Za-z][\w-]*)\s+(\S+)", value):
        scheme, bare = with_scheme.groups()
        yield bare
        if scheme.lower() == "basic":
            try:
                pair = base64.b64decode(bare + "=" * (-len(bare) % 4)).decode()
            except ValueError:
                return
            yield from (pair, *pair.split(":", 1))


def _spellings(char: str) -> str:
    """A pattern for one character as it is, or as a url, JSON or a web page writes it."""
    if char.isascii() and char.isalnum():
        return char
    in_url = "".join(f"%{byte:02x}" for byte in char.encode("utf-8", "replace"))
    ways = [json.dumps(char)[1:-1], f"\\{char}", in_url, html.escape(char), char]
    if char == " ":
        ways.append("+")
    return f"(?:{'|'.join(f'(?i:{re.escape(way)})' for way in dict.fromkeys(ways))})"


def _pattern_for(value: str) -> str:
    body = "".join(map(_spellings, value))
    if len(value) < SHORT_LIMIT:
        left = r"(?<!\w)" if (value[0].isalnum() or value[0] == "_") else r"(?<!\S)"
        right = r"(?!\w)" if (value[-1].isalnum() or value[-1] == "_") else r"(?!\S)"
        return f"{left}{body}{right}"
    return body


class Hide:
    """The one place that knows every login, cookie and conversation id of a run."""

    def __init__(self) -> None:
        self._values: set[str] = set()
        self._compiled: re.Pattern[str] | None = None

    @classmethod
    def from_spec(cls, spec: AppSpec) -> Hide:
        """Collect every login in the app file."""
        hide = cls()
        for name, value in spec.headers.items():
            hide.add_header(name, value)
        for entry in spec.logins.values():
            for name, value in entry.items():
                hide.add_header(name, value, login=True)
        hide._add_url(spec.url)
        calls = [spec.ask, spec.start, spec.upload, spec.remove]
        calls.extend(secret.set_call for secret in spec.secrets)
        for call in filter(None, calls):
            for name, value in call.headers.items():
                hide.add_header(name, value)
            hide._add_url(call.path)
            hide._add_fields(call.body)
        if spec.upload:
            hide._add_fields(spec.upload.form)
        return hide

    def add(self, value: str) -> None:
        """Remember a login in all its forms. A plain word stays readable, whatever it is for."""
        for form in _forms(value.strip()):
            if len(form) >= SHORTEST and not _WORD.fullmatch(form) and form not in self._values:
                self._values.add(form)
                self._compiled = None

    def _add_if_login(self, name: str, value: str, *, like_a_key: bool = False) -> None:
        """Remember a named value when its name says "login", or when it looks like one."""
        if _PLACEHOLDER.search(value):
            # Filled in for each call. What stands around it can still be a key.
            for part in _PLACEHOLDER.split(value):
                self._add_if_login("", part)
        elif is_login_name(name) or like_a_key or _looks_random(value):
            self.add(value)

    def add_header(self, name: str, value: str, *, login: bool = False) -> None:
        """Remember a header from the app file. ``login`` is for one that says who somebody is."""
        long = login or len(value) >= LONG_AS_A_KEY
        like_a_key = long and name.lower() not in HARMLESS and not _WORDS.fullmatch(value)
        self._add_if_login(name, value, like_a_key=like_a_key)
        if name.lower() == "cookie":
            for pair in value.split(";"):
                self.add_set_cookie(pair)

    def add_url_login(self, url: str) -> None:
        """Remember the name and password in an address, as they are sent."""
        login, at, _ = urlsplit(url).netloc.rpartition("@")
        if at:
            sent = base64.b64encode(unquote(login).encode()).decode()
            self.add_header("Authorization", f"Basic {sent}")

    def _add_url(self, url: str) -> None:
        """Remember what is a login in an address, or in the path of a call."""
        try:
            parts = urlsplit(url)
        except ValueError:
            return  # it cannot be sent either
        self.add_url_login(url)
        for name, value in parse_qsl(parts.query):
            self._add_if_login(name, value)
        for step in parts.path.split("/"):
            self._add_if_login("", unquote(step))

    def _add_fields(self, data: Any, name: str = "") -> None:
        """Remember every login in a body, by the name of its field."""
        for field, value in _named(data, name):
            # A call that changes a setting often says which one in a field named "key".
            if not (field.lower() == "key" and _WORDS.fullmatch(value)):
                self._add_if_login(field, value)

    def add_set_cookie(self, header: str) -> None:
        """Remember a cookie, unless it is a setting such as "dark=true"."""
        pair = header.partition(";")[0]
        value = pair.partition("=")[2].strip().strip('"')
        if len(value) >= SHORT_LIMIT and not _WORD.fullmatch(value):
            self.add(pair)
            self.add(value)

    def add_response_headers(self, headers: httpx.Headers) -> None:
        """Remember the cookies and logins that the app gave."""
        for name, value in headers.multi_items():
            if name.lower() == "set-cookie":
                self.add_set_cookie(value)
            elif is_login_name(name):
                self.add(value)

    def add_start_data(self, data: Any, session_id: str) -> None:
        """Remember the id of a conversation, and any login that came with it."""
        if len(session_id) >= SHORT_LIMIT:
            self.add(session_id)
        self._add_fields(data)

    def _pattern(self) -> re.Pattern[str] | None:
        if self._compiled is None and self._values:
            ordered = sorted(self._values, key=lambda item: (-len(item), item))
            self._compiled = re.compile("|".join(map(_pattern_for, ordered)))
        return self._compiled

    def text(self, value: str, *, keep: str = "") -> str:
        """Replace every known login with ``[REDACTED]``. ``keep`` always stays readable."""
        pattern = self._pattern()
        if not value or pattern is None:
            return value
        parts = value.split(keep) if keep else [value]
        return keep.join(pattern.sub(REDACTED, part) for part in parts)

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
