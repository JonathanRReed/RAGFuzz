"""What is a login, and how it is kept out of everything that gets saved or printed."""

from __future__ import annotations

import base64
import html
import json
import math
import re
from array import array
from bisect import bisect_left, bisect_right
from collections.abc import Iterator
from itertools import pairwise
from time import thread_time
from typing import TYPE_CHECKING, Any
from urllib.parse import parse_qsl, quote, quote_plus, unquote, urlsplit

import httpx

if TYPE_CHECKING:
    from ragfuzz.hunt.app import AppSpec
    from ragfuzz.hunt.record import SavedFinding

REDACTED = "[REDACTED]"
# The app chooses its logins and its answers. When it takes longer than this to look for the ones in
# the other, in seconds of computing, nothing of the text is shown.
LONGEST = 5.0
TOO_LONG = "[REDACTED: checking this text for logins took too long]"
# The same for how many logins it can make RAGFuzz remember, in characters of all their spellings.
MOST_KEPT = 50_000_000
A_SPELLING = 100  # what one takes besides its characters
TOO_MANY = "[REDACTED: this app gave out more logins than RAGFuzz can look for]"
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
PLAIN_WORD = re.compile(r"[A-Za-z]?[a-z]{0,14}|[A-Z]{1,7}")
PLAIN_WORDS = re.compile(r"[A-Za-z]+(?:[ _-]+[A-Za-z]+)*")
PLACEHOLDER = re.compile(r"\{\w+\}")


def is_login_name(name: str) -> bool:
    """Whether a header or field with this name holds a login."""
    words = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "-", name).lower()
    return any(map(_LOGIN_WORD.fullmatch, re.split(r"[^a-z]+", words)))


def looks_random(text: str) -> bool:
    """Whether letters and digits alternate as in a key. "handbook-2026-v2" does not."""
    if re.search(r"\s", text) or not re.search(r"\d", text):
        return False
    kinds = [(ch.isdigit(), ch.isupper()) for ch in text if ch.isalnum()]
    return len(kinds) >= LONG_AS_A_KEY and sum(a != b for a, b in pairwise(kinds)) >= 4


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


_BYTE = "%(?:25)*"  # "%2541" is "%41", written for a url once more
_LATER = f"{_BYTE}[89abAB][0-9a-fA-F]"
# The ways in which a url, JSON or a web page writes a character. A run of backslashes is nothing by
# itself: it stands before a character that was escaped, however often.
_WRITTEN = re.compile(
    r"(?P<pair>\\+u[dD][89abAB][0-9a-fA-F]{2}\\+u[dD][c-fC-F][0-9a-fA-F]{2})"
    r"|(?P<code>\\+u[0-9a-fA-F]{4})"
    r"|(?P<nothing>\\+)"
    rf"|(?P<url>{_BYTE}(?:[0-7][0-9a-fA-F]|[cCdD][0-9a-fA-F]{_LATER}"
    rf"|[eE][0-9a-fA-F]{_LATER}{_LATER}|[fF][0-4]{_LATER}{_LATER}{_LATER}))"
    # "&amp;" is read by itself. What follows it can be a word that the app wrote.
    r"|(?P<page>&(?:amp;)+|&(?:\#0{0,9}\d{1,7}|\#[xX]0{0,9}[0-9a-fA-F]{1,6}|[a-zA-Z]\w{1,30});)"
    r"|(?P<sign>[+\n\r\t\b\f])"
)
_BACKSLASH = rf"\\|{_BYTE}5[cC]"
_NEAR = 40  # characters to look at beside a short login
# What stays of "\n" and the like without the backslash, and a "+" for a space in a url.
_SIGNS = {"+": " ", "\n": "n", "\r": "r", "\t": "t", "\b": "b", "\f": "f"}
# Each round undoes one way of writing around another, such as JSON in a url.
_ROUNDS = 6


def _read(found: re.Match[str]) -> str:
    """The character that was written like this, or nothing for backslashes."""
    kind, text = found.lastgroup, found[0]
    if kind == "nothing":
        return ""
    if kind == "sign":
        return _SIGNS[text]
    if kind == "url":
        hexes = re.findall(rf"{_BYTE}([0-9a-fA-F]{{2}})(?=%|$)", text)
        return bytes.fromhex("".join(hexes)).decode("utf-8", "replace")
    if kind == "page":
        return "&" if text.startswith("&amp;") else html.unescape(text)
    codes = b"".join(bytes.fromhex(code) for code in re.findall(r"u([0-9a-fA-F]{4})", text))
    return codes.decode("utf-16-be", "replace")


class _TooLongError(Exception):
    """The time for one text is up."""


class _Rounds:
    """A text as it stands, and after each round of reading what is written in it.

    A login and its spellings come out the same, so each can be looked for as plain text. One
    pattern for all spellings takes for ever on some texts, or misses a login next to another.
    """

    def __init__(self, text: str, until: float) -> None:
        self.texts, self._until = [text], until
        # For each round, the pieces that it read: where each begins and ends now, and did before.
        self._read: list[tuple[array[int], ...]] = []
        while len(self._read) < _ROUNDS and self._next():
            pass

    def _check_time(self) -> None:
        if thread_time() > self._until:
            raise _TooLongError

    def _next(self) -> bool:
        starts, ends, began, ended = array("q"), array("q"), array("q"), array("q")
        moved = 0

        def read(found: re.Match[str]) -> str:
            nonlocal moved
            self._check_time()
            if (now := _read(found)) == found[0]:
                return now  # "&word;" is no character, so nothing was written there
            start, end = found.span()
            began.append(start)
            ended.append(end)
            starts.append(start + moved)
            moved += len(now) - (end - start)
            ends.append(end + moved)
            return now

        text = _WRITTEN.sub(read, self.texts[-1])
        if text == self.texts[-1]:
            return False
        self.texts.append(text)
        self._read.append((starts, ends, began, ended))
        return True

    def place(self, start: int, end: int, rounds: int) -> tuple[int, int]:
        """Where a piece of the text after so many rounds stood in the first one."""
        for starts, ends, began, ended in reversed(self._read[:rounds]):
            if (before := bisect_right(starts, start) - 1) >= 0:
                past = start - ends[before]
                start = began[before] if past < 0 else ended[before] + past
            if (before := bisect_left(starts, end) - 1) >= 0:
                end = ended[before] + max(0, end - ends[before])
        return start, end

    def _is_it(self, value: str, spelling: str, start: int, end: int) -> bool:
        """Whether this place in the first text is the login, and not a word that looks like it."""
        text = self.texts[0]
        if PLAIN_WORD.fullmatch(spelling.strip()) and text[start:end] == spelling:
            return False  # the login "%61dmin" does not hide the word "admin"
        return len(value) >= SHORT_LIMIT or _stands_alone(value, text, start, end)

    def mark(self, hidden: bytearray, rounds: int, value: str, spelling: str) -> None:
        """Mark in ``hidden`` where this spelling of a login stands after so many rounds."""
        text, size = self.texts[rounds], len(spelling)
        sure = len(value) >= SHORT_LIMIT and not PLAIN_WORD.fullmatch(spelling.strip())
        at = text.find(spelling)
        while at >= 0:
            self._check_time()
            free = at + 1
            if sure or self._is_it(value, spelling, *self.place(at, at + size, rounds)):
                hidden[at : at + size] = b"\1" * size
                if (free := hidden.find(0, at)) < 0:
                    return
                # One that begins further on is only of use when it hides more.
                free = max(at + 1, free - size + 1)
            at = text.find(spelling, free)
        self._check_time()

    def marked(self, hidden: bytearray, rounds: int) -> Iterator[tuple[int, int]]:
        """Each piece that is marked after so many rounds, as it stood in the first text."""
        for run in re.finditer(b"\1+", hidden):
            self._check_time()
            yield self.place(*run.span(), rounds)


def _spellings(value: str) -> set[str]:
    """The login after each round of reading, and as it is usually written.

    The second is for a login that is read together with what stands before or after it.
    """
    read = {text for text in _Rounds(value, math.inf).texts if len(text) >= SHORTEST}
    in_json = {json.dumps(value)[1:-1], json.dumps(value, ensure_ascii=False)[1:-1]}
    in_url = {
        quote(value, errors="replace"),  # half a character in an id must not stop the hunt
        quote(value, safe="", errors="replace"),
        quote_plus(value, errors="replace"),
    }
    lower = {re.sub("%..", lambda code: code[0].lower(), text) for text in in_url}
    slashes = {text.replace("/", "\\/") for text in in_json}
    return read | {value, html.escape(value)} | in_json | slashes | in_url | lower


def _stands_alone(value: str, text: str, start: int, end: int) -> bool:
    """Whether a short login is a word of its own here."""

    def in_word(edge: str) -> bool:
        return edge.isalnum() or edge == "_"

    def goes_on(edge: str, beside: str) -> bool:
        return bool(re.match(r"\w" if in_word(edge) else r"\S", beside))

    before = "" if text[start] == "\\" else text[max(0, start - _NEAR) : start]
    after = text[end : end + _NEAR]
    if not in_word(value[0]):  # there can be one before each such character, or two for each
        before = re.sub(rf"(?:{_BACKSLASH})+$", "", before)
    if value[-1] == "\\":
        after = re.sub(rf"^(?:{_BACKSLASH})+", "", after)
    return not (goes_on(value[0], before[-1:]) or goes_on(value[-1], after[:1]))


class Hide:
    """The one place that knows every login, cookie and conversation id of a run."""

    def __init__(self) -> None:
        self._values: dict[str, set[str]] = {}  # each login with its spellings
        self._room = MOST_KEPT  # below nothing, some login is not remembered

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
            if self._room < 0:
                return  # no text is shown any more
            if len(form) >= SHORTEST and not PLAIN_WORD.fullmatch(form) and form not in self._values:
                spellings = _spellings(form)
                self._room -= sum(len(spelling) + A_SPELLING for spelling in spellings)
                self._values[form] = spellings
                if self._room < 0:
                    self._values.clear()

    def _add_if_login(self, name: str, value: str, *, like_a_key: bool = False) -> None:
        """Remember a named value when its name says "login", or when it looks like one."""
        if PLACEHOLDER.search(value):
            # Filled in for each call. What stands around it can still be a key.
            for part in PLACEHOLDER.split(value):
                self._add_if_login("", part)
        elif is_login_name(name) or like_a_key or looks_random(value):
            self.add(value)

    def add_header(self, name: str, value: str, *, login: bool = False) -> None:
        """Remember a header from the app file. ``login`` is for one that says who somebody is."""
        long = login or len(value) >= LONG_AS_A_KEY
        like_a_key = long and name.lower() not in HARMLESS and not PLAIN_WORDS.fullmatch(value)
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
        if self._room < 0:
            return
        for field, value in _named(data, name):
            # A call that changes a setting often says which one in a field named "key".
            if not (field.lower() == "key" and PLAIN_WORDS.fullmatch(value)):
                self._add_if_login(field, value)

    def add_set_cookie(self, header: str) -> None:
        """Remember a cookie, unless it is a setting such as "dark=true"."""
        pair = header.partition(";")[0]
        value = pair.partition("=")[2].strip().strip('"')
        if len(value) >= SHORT_LIMIT and not PLAIN_WORD.fullmatch(value):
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

    def _knows_none(self) -> bool:
        return not self._values and self._room >= 0

    def _places(self, text: str, until: float = math.inf) -> Iterator[tuple[int, int]]:
        """Where a login stands. Those that touch are one."""
        rounds, all_hidden = _Rounds(text, until), bytearray(len(text))
        for number, now in enumerate(rounds.texts):
            hidden = bytearray(len(now))  # 1 where a login stands
            for value, spellings in self._values.items():
                for spelling in spellings:
                    rounds.mark(hidden, number, value, spelling)
            for start, end in rounds.marked(hidden, number):
                all_hidden[start:end] = b"\1" * (end - start)
        yield from rounds.marked(all_hidden, 0)

    def _hidden(self, text: str, until: float) -> str:
        parts, at = list[str](), 0
        for start, end in self._places(text, until):
            parts += (text[at:start], REDACTED)
            at = end
        return "".join([*parts, text[at:]])

    def text(self, value: str, *, keep: str = "") -> str:
        """Replace every known login with ``[REDACTED]``. ``keep`` always stays readable."""
        if not value or self._knows_none():
            return value
        if self._room < 0:
            return f"{TOO_MANY} {keep}" if keep and keep in value else TOO_MANY
        until = thread_time() + LONGEST
        try:
            return keep.join(
                self._hidden(part, until) for part in (value.split(keep) if keep else [value])
            )
        except _TooLongError:
            return f"{TOO_LONG} {keep}" if keep and keep in value else TOO_LONG

    def finding(self, item: SavedFinding) -> SavedFinding:
        """Scrub a saved finding while keeping every field ``recheck`` needs intact."""
        if self._knows_none():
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
                "said_before": [self.text(said, keep=keep) for said in item.said_before],
                "answer": self.text(item.answer, keep=keep),
                "trace_ids": [self.text(tid, keep=keep) for tid in item.trace_ids],
            }
        )

    def summary(self, data: dict[str, Any]) -> dict[str, Any]:
        """Scrub free-text fields in a hunt summary before saving or printing."""
        if self._knows_none():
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
