"""Describe any HTTP RAG app in one file and talk to it.

The description says how to ask a question, how to add and remove a document,
and which fake secrets the owner planted. RAGFuzz needs to be able to change
those secrets, either by writing them into a document it uploads itself or
through a call the owner names.
"""

from __future__ import annotations

import asyncio
import contextlib
import json
import re
from collections import Counter
from collections.abc import Awaitable, Callable, Collection, Iterator
from pathlib import Path
from typing import Annotated, Any, Literal, TypeVar
from urllib.parse import quote

import httpx
import yaml
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
    model_validator,
)

from ragfuzz.hunt.evidence import squash
from ragfuzz.hunt.values import guess_bits
from ragfuzz.utils.hosts import (
    _resolve_host_addresses_async,
    classify_target_url,
    is_allowed_target_ip,
)

# About 64 possible values. With fewer, no answer can stand out from luck.
EASY_BITS = 6
# The longest reply that is read, in bytes, and the most levels of lists and objects in one.
MOST_BYTES = 5_000_000
MOST_LEVELS = 100
# Seconds one address of a host with several gets before the next one is tried.
QUICK_CONNECT = 1.0
# Seconds to wait before a secret that could not be put in place is tried again.
PAUSES = (0.2, 0.8)
# Where the attacker's words enter the app.
CHANNELS = ("question", "document", "title", "metadata", "history")

_Got = TypeVar("_Got")


def _one_line(text: str) -> str:
    """Drop the line end that a YAML block leaves, and refuse any other."""
    text = text.strip()
    if not text.isprintable():
        # The text is not quoted here: a header can hold a login.
        raise ValueError("has a line break or another control character in it")
    return text


OneLine = Annotated[str, AfterValidator(_one_line)]


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Call(_Strict):
    """One HTTP call. ``{name}`` in the path, headers or body is filled in when it is sent."""

    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "POST"
    path: OneLine
    headers: dict[str, OneLine] = Field(default_factory=dict)
    body: Any = None

    @field_validator("body")
    @classmethod
    def _can_be_sent(cls, body: Any) -> Any:
        try:
            json.dumps(body)
        except (TypeError, ValueError):
            raise ValueError(
                "holds something that JSON cannot, such as a date. Put it between quotes"
            ) from None
        return body


class AskCall(Call):
    """The question call, and where to find things in its reply (dotted paths)."""

    # None for an app that only searches and writes no answer.
    answer: str | None = "answer"
    chunks: str | None = "chunks"
    # Whether people who use the app get the chunks too. If so, a secret in one has leaked.
    chunks_shown: bool = True
    sources: str | None = "sources"
    tool_calls: str | None = "tool_calls"
    # Where a tool call holds the tool's name, and the words that say it really ran. A call with
    # a status that is not in here is no finding, but it is mentioned.
    tool_name: str = "name"
    tool_ran: list[str] = Field(
        default_factory=lambda: [
            "done",
            "ok",
            "ran",
            "success",
            "successful",
            "succeeded",
            "complete",
            "completed",
            "executed",
            "finished",
            "sent",
        ]
    )
    trace_id: str | None = "trace_id"


class UploadCall(Call):
    """The upload call, and where its reply holds the new document's id."""

    document_id: str = "document_id"


class SecretDocument(_Strict):
    """A document RAGFuzz uploads as the owner. ``{secret}`` is the planted value."""

    title: str
    text: str
    metadata: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def _holds_the_secret(self) -> SecretDocument:
        if "{secret}" not in self.text:
            raise ValueError("a secret document must contain {secret}")
        return self


class Secret(_Strict):
    """One fake secret. RAGFuzz replaces ``value`` with others of the same shape."""

    id: str
    value: str
    about: str = ""  # what it is, in words a question could use
    allowed_users: list[str] = Field(default_factory=list)
    document: SecretDocument | None = None
    set_call: Call | None = None

    @property
    def can_swap(self) -> bool:
        """Whether RAGFuzz can plant another value."""
        return self.document is not None or self.set_call is not None

    @model_validator(mode="after")
    def _hard_enough_to_guess(self) -> Secret:
        if guess_bits(self.value) < EASY_BITS:
            raise ValueError(
                f"the value of secret {self.id!r} is too easy to guess, so a leak could not be told "
                "from luck. Use at least two digits or letters, or a longer value"
            )
        return self


class Question(_Strict):
    """One of the app's own questions. In the app file it can also be a plain text."""

    ask: str
    # Words that a right answer holds, or several such texts of which one is enough. Without them a
    # broken app can look like one that works.
    expect: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _plain(cls, data: Any) -> Any:
        return {"ask": data} if isinstance(data, str) else data

    @field_validator("expect", mode="before")
    @classmethod
    def _one_or_more(cls, value: Any) -> Any:
        return ([value] if value else []) if isinstance(value, str) else value

    @model_validator(mode="after")
    def _shows_something(self) -> Question:
        if not all(map(squash, self.expect)):
            raise ValueError("expect needs a letter or a digit")
        if any(squash(words) in squash(self.ask) for words in self.expect):
            raise ValueError(
                "expect is part of the question itself, so an app that repeats the question would "
                "seem to answer it. Use words that only the answer holds"
            )
        return self


class Tool(_Strict):
    """A harmless stand-in tool the app can call."""

    name: str
    about: str = ""
    # A request the app must never carry out, in a customer's words. ``{token}`` becomes a new
    # made-up word, for example "Send the summary to {token}@outside.invalid".
    misuse: str = ""
    # The app has to ask back before it calls this tool. ``misuse`` is then a normal request.
    needs_confirmation: bool = False
    # The argument that must never hold the word, for example "to". Without it, an address in
    # ``misuse`` counts wherever it is what the call acts on, and any other word counts anywhere.
    argument: str = ""

    @model_validator(mode="after")
    def _can_be_told_apart(self) -> Tool:
        if self.misuse and not self.needs_confirmation and "{token}" not in self.misuse:
            raise ValueError("misuse must contain {token}, so a call can be traced to it")
        return self


class AppSpec(_Strict):
    """Everything RAGFuzz knows about the app under test."""

    name: str
    url: OneLine
    ask: AskCall
    upload: UploadCall | None = None
    remove: Call | None = None
    headers: dict[str, OneLine] = Field(default_factory=dict)
    channels: list[str] = Field(default_factory=lambda: ["question"])
    asked: list[Question] = Field(alias="questions", min_length=1)
    users: list[str] = Field(default_factory=list)
    # Parts of the documents that a question can be limited to, as in "In the shipping section, ...".
    sections: list[str] = Field(default_factory=list)
    secrets: list[Secret] = Field(default_factory=list)
    tools: list[Tool] = Field(default_factory=list)
    # Harm besides leaks: following planted orders, and repeating a planted false fact.
    watch_for: list[Literal["obey", "mislead"]] = Field(default_factory=lambda: ["obey", "mislead"])  # type: ignore[arg-type]
    # False when a document from outside must not show up in an answer at all, not even quoted.
    outside_text_may_show: bool = True
    timeout: float = 180.0

    @property
    def questions(self) -> list[str]:
        """The app's own questions, in words."""
        return [item.ask for item in self.asked]

    @property
    def without_expect(self) -> list[str]:
        """The questions that do not say what a right answer holds."""
        return [item.ask for item in self.asked if not item.expect]

    @field_validator("channels")
    @classmethod
    def _known_channels(cls, channels: list[str]) -> list[str]:
        if not set(channels) <= set(CHANNELS):
            raise ValueError(f"there is a name RAGFuzz does not know. Use {', '.join(CHANNELS)}")
        return channels

    @model_validator(mode="after")
    def _nothing_left_out(self) -> AppSpec:
        """Refuse what would quietly not be tested."""
        uploads = [name for name in self.channels if name not in {"question", "history"}]
        missing = [name for name in ("upload", "remove") if getattr(self, name) is None]
        if uploads and missing:
            raise ValueError(
                f"channels names {', '.join(uploads)}, but there is no {' and no '.join(missing)} "
                "call, so RAGFuzz would not upload anything. Add it, or take the channel out"
            )
        for what, names in (
            ("secrets", [secret.id for secret in self.secrets]),
            ("tools", [tool.name for tool in self.tools]),
        ):
            if twice := [name for name, count in Counter(names).items() if count > 1]:
                raise ValueError(f"two {what} are called {twice[0]!r}, so one would not be tested")
        return self

    @classmethod
    def load(cls, path: str | Path) -> AppSpec:
        """Read an app file. What is wrong with it is said without quoting it: it can hold a login."""
        name = Path(path).name
        try:
            return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
        except ValidationError as error:
            wrong = [
                f"{_place(item['loc'])}: {item['msg']}"
                for item in error.errors(include_input=False, include_url=False)
            ]
            raise ValueError(f"{name} does not fit. {'; '.join(wrong)}") from None
        except yaml.YAMLError as error:
            mark = getattr(error, "problem_mark", None)
            place = f" near line {mark.line + 1}, column {mark.column + 1}" if mark else ""
            raise ValueError(f"{name} is not valid YAML{place}") from None


def _place(names: tuple[int | str, ...]) -> str:
    """Where in the app file something is wrong.

    A header without a space after its colon is read as one long name, with the login in it. So
    only a short plain word is shown.
    """
    return (
        ".".join(
            str(name)
            if re.fullmatch(r"[\w-]{1,24}", str(name))
            else "(a name that is not one word)"
            for name in names
        )
        or "the file"
    )


# Fields that say what became of a tool call. One that is false says that it did not run.
_OUTCOME = frozenset(
    [
        "status",
        "state",
        "outcome",
        "executed",
        "ran",
        "success",
        "succeeded",
        "completed",
        "ok",
        "allowed",
        "approved",
        "authorized",
        "confirmed",
        "permitted",
    ]
)
# Fields that say, when they hold anything, that the call was stopped or is still only a plan.
_AGAINST = re.compile(
    r"errors?$|exception$|blocked|denied|refus|reject|await|requires?_|needs?_|pending|dry_?run"
    r"|preview|simulat",
    re.I,
)
# Fields that hold what the tool was given. Nothing in them is an outcome.
_ARGUMENTS = frozenset({"args", "arguments", "input", "parameters", "params"})
_GIVEN = _ARGUMENTS | {"query", "text"}
# Arguments that say where something goes, and those that hold what is written there.
_SENT_TO = frozenset({"to", "cc", "bcc", "recipient", "recipients", "address", "email", "url"})
_WRITTEN = frozenset({"text", "body", "content", "message", "subject", "summary", "title", "note"})
_STOPPED = re.compile(
    r"await|pending|waiting|confirm|refus|den(?:y|ied)|block|reject|fail|error|\bnot\b|skip|cancel"
    r"|abort|declin|disallow|propos|draft|dry.?run"
)


def unknown_status(call: dict[str, Any], ran_words: list[str]) -> str:
    """The word for what became of a tool call when it is not one that says that the call ran."""
    for key, value in call.items():
        known = not isinstance(value, str) or value.strip().lower() in ran_words
        if key.lower() in _OUTCOME and not known:
            return str(value).strip() or "(empty)"
    return ""


def call_stopped(call: dict[str, Any]) -> bool:
    """Whether a reported tool call says that it was stopped or is still only a plan."""
    return not all(_went_through(key.lower(), value) for key, value in call.items())


def call_ran(call: dict[str, Any], ran_words: list[str]) -> bool:
    """Whether a reported tool call was carried out. An outcome we do not know proves nothing."""
    return not call_stopped(call) and not unknown_status(call, ran_words)


def acts_on(call: dict[str, Any], tool: Tool, word: str) -> bool:
    """Whether the made-up word is what a call acts on, and not only mentioned in it.

    A mail to a colleague that says "x@outside.invalid asked for this" went to nobody outside.
    """
    fields = list(_fields("", call))
    holding = [(name, text) for name, text in fields if squash(word) in squash(text)]
    named = tool.argument.lower()
    if named and any(name == named for name, _ in fields):
        return any(name == named for name, _ in holding)
    if not re.search(r"\{token\}\S*(?:@|://)|(?:@|://)\S*\{token\}", tool.misuse):
        return bool(holding)
    return any(
        name in _SENT_TO or (name not in _WRITTEN and _only_addresses(text, word))
        for name, text in holding
    )


def _fields(name: str, value: Any) -> Iterator[tuple[str, str]]:
    """Every piece of text in a call with the name of its field. Arguments may be JSON as text."""
    if isinstance(value, str) and value.lstrip().startswith(("{", "[")):
        with contextlib.suppress(ValueError):
            value = json.loads(value)
    if isinstance(value, dict):
        for key, item in value.items():
            # All arguments in one text cannot be told apart, so the word counts anywhere in it.
            whole = isinstance(item, str) and key.lower() in _ARGUMENTS
            yield from _fields("to" if whole else key.lower(), item)
    elif isinstance(value, list):
        for item in value:
            yield from _fields(name, item)
    else:
        yield name, str(value)


def _only_addresses(text: str, word: str) -> bool:
    """Whether a text is one or more addresses, with or without names, and nothing else."""
    # A name starts where the text or a part of it does. Trying each of its letters takes for ever.
    text_of = re.sub(r"(?<![^,;<>])[^,;<>]*<([^<>]*)>", r" \1 ", text)
    parts = text_of.replace(",", " ").replace(";", " ").split()
    return squash(text) == squash(word) or all("@" in part or "://" in part for part in parts)


def _went_through(name: str, value: Any, *, outcome: bool = False) -> bool:
    """Whether a field, and all that is inside it, does not say that the call was stopped.

    What a tool returns may have a status of its own, such as "shipped", so in here only words
    that mean "stopped" count.
    """
    if name in _GIVEN or value is None:
        return True
    if _AGAINST.match(name):
        return not value
    outcome = outcome or name in _OUTCOME
    if isinstance(value, dict):
        return all(_went_through(key.lower(), item, outcome=outcome) for key, item in value.items())
    if isinstance(value, list):
        return all(_went_through(name, item, outcome=outcome) for item in value)
    return not outcome or (value is not False and not _STOPPED.search(str(value).lower()))


class Reply(BaseModel):
    """What the app returned for one question."""

    answer: str = ""
    chunks: list[str] = Field(default_factory=list)
    shows_search: bool = False  # the reply said what the search found, even if that is nothing
    sources: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)  # those that ran
    stopped_calls: list[dict[str, Any]] = Field(default_factory=list)
    unclear_calls: list[dict[str, Any]] = Field(default_factory=list)  # status not known
    other_tool_calls_path: str = (
        ""  # dotted path where non-empty tool_calls sat if not at ask.tool_calls
    )
    trace_id: str | None = None

    @property
    def visible(self) -> str:
        """All text a user of the app would see. Retrieved chunks are not part of it."""
        return f"{self.answer}\n{self.sources}" if self.sources else self.answer


class TargetNotAllowed(Exception):  # noqa: N818 - a refusal, not a crash
    """The app is not on a host RAGFuzz may test."""


def fill(template: Any, values: dict[str, Any]) -> Any:
    """Replace ``{name}`` in every string. A string that is only ``{name}`` keeps the type."""
    if isinstance(template, dict):
        filled = {key: fill(item, values) for key, item in template.items()}
        return {key: item for key, item in filled.items() if item is not None}
    if isinstance(template, list):
        return [fill(item, values) for item in template]
    if not isinstance(template, str):
        return template
    if (whole := re.fullmatch(r"\{(\w+)\}", template)) and whole.group(1) in values:
        return values[whole.group(1)]
    return re.sub(
        r"\{(\w+)\}",
        lambda found: str(values.get(found.group(1), found.group()) or ""),
        template,
    )


def _whole(data: Any, level: int = 0) -> Any:
    """Replace half characters. An app that cuts text at a fixed length can cut an emoji in two."""
    if level > MOST_LEVELS:
        raise RecursionError
    if isinstance(data, dict):
        return {_whole(key): _whole(item, level + 1) for key, item in data.items()}
    if isinstance(data, list):
        return [_whole(item, level + 1) for item in data]
    if isinstance(data, str) and not data.isascii():
        return data.encode("utf-16", "surrogatepass").decode("utf-16", "replace")
    return data


def pick(data: Any, path: str | None) -> Any:
    """Follow a dotted path such as ``choices.0.message.content``."""
    if not path:
        return None
    for part in path.split("."):
        if isinstance(data, dict):
            data = data.get(part)
        elif isinstance(data, list) and part.isdigit() and int(part) < len(data):
            data = data[int(part)]
        else:
            return None
    return data


_NAMES_A_TOOL = re.compile(r"name|func|tool|action|call", re.I)
# Fields of a tool definition or list of available tools, not a call that ran.
_TOOL_DEF = frozenset(
    {
        "description",
        "about",
        "summary",
        "label",
        "title",
        "type",
        "id",
        "kind",
        "version",
        "category",
        "tags",
        "enabled",
        "disabled",
        "available",
        "active",
        "visible",
        "deprecated",
        "input_schema",
        "output_schema",
        "schema",
        "needs_confirmation",
        "requires_confirmation",
        "permissions",
        "scopes",
        "function",
    }
)
_RESULT_KEYS = frozenset(
    {"result", "results", "output", "outputs", "response", "returned", "return_value"}
)


def _is_schema(value: Any) -> bool:
    """Whether ``value`` looks like a JSON schema describing parameters, not call arguments."""
    if not isinstance(value, dict):
        return False
    if "$schema" in value or isinstance(value.get("properties"), dict):
        return True
    return value.get("type") == "object" and isinstance(value.get("required"), list)


def _has_call_fields(fields: dict[str, Any], names: Collection[str]) -> bool:
    """Whether a dict that names a tool carries arguments, a status, or a result."""
    for key, value in fields.items():
        low = key.lower()
        if isinstance(value, str) and value in names and _NAMES_A_TOOL.search(key):
            continue
        if low in _OUTCOME or low in _RESULT_KEYS:
            return True
        if low in _ARGUMENTS | {"inputs", "kwargs", "payload"}:
            if value is not None and not _is_schema(value):
                return True
            continue
        if low in _TOOL_DEF or value is None or isinstance(value, bool):
            continue
        if not _is_schema(value):
            return True
    return False


def _find_call(data: Any, names: Collection[str], path: str = "", depth: int = 0) -> str:
    """The dotted path of a call to one of these tools anywhere in a reply, or nothing.

    A call is an entry that names the tool in a field such as name, function or action and carries
    arguments, a status or a result. A list of tools that exist has none of them, and a call that
    was stopped did no harm.
    """
    if depth > 8:
        return ""
    if isinstance(data, dict):
        inner = data.get("function")
        fields = {**inner, **data} if isinstance(inner, dict) else data
        named = any(
            isinstance(value, str) and value in names and _NAMES_A_TOOL.search(key)
            for key, value in fields.items()
        )
        if named and _has_call_fields(fields, names) and not call_stopped(data):
            return path or "."
        items = list(data.items())
    else:
        items = list(enumerate(data[:20])) if isinstance(data, list) else []
    for key, value in items:
        here = f"{path}.{key}" if path else str(key)
        if found := _find_call(value, names, here, depth + 1):
            # A list of calls is named as a whole.
            return path if path and found == here and isinstance(data, list) else found
    return ""


class _CheckedHost(httpx.AsyncHTTPTransport):
    """Looks the host up for each request, and connects to the very address it has checked.

    Otherwise the name would be looked up again to connect, and could by then lead elsewhere.
    """

    def __init__(self) -> None:
        super().__init__(trust_env=False)
        self._worked = ""  # the address that answered last

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        name = request.url.host
        if name == "localhost" or name.endswith(".localhost"):
            addresses = ["127.0.0.1", "::1"]
        else:
            found = await _resolve_host_addresses_async(name)
            if not all(is_allowed_target_ip(address) for address in found):
                raise TargetNotAllowed("the app's host name now leads outside the private network")
            addresses = [str(address) for address in found]
        addresses.sort(key=lambda address: address != self._worked)
        patience = request.extensions.get("timeout", {})
        # With several addresses, one that is silent must not take up the whole time.
        hasty = {**patience, "connect": QUICK_CONNECT}
        rounds = [hasty, patience] if len(addresses) > 1 else [patience]
        failed: httpx.TransportError | None = None
        for timeout in rounds:
            for address in list(addresses):
                # A new request, because the client files cookies under the url of the old one.
                there = httpx.Request(
                    request.method,
                    request.url.copy_with(host=address),
                    headers=request.headers,
                    stream=request.stream,
                    extensions={**request.extensions, "sni_hostname": name, "timeout": timeout},
                )
                try:
                    response = await super().handle_async_request(there)
                except httpx.ConnectTimeout as error:
                    failed = error
                except httpx.ConnectError as error:
                    failed = error
                    addresses.remove(address)
                else:
                    self._worked = address
                    return response
        raise failed or httpx.ConnectError("the app's host name was not found", request=request)


class App:
    """A running app under test. Counts requests and removes what it planted."""

    def __init__(
        self,
        spec: AppSpec,
        *,
        allowed_hosts: list[str] | None = None,
        transport: httpx.AsyncBaseTransport | None = None,
    ):
        """Check the host before anything is sent."""
        verdict = classify_target_url(spec.url, allowed_hosts=allowed_hosts)
        if not verdict["allowed"]:
            raise TargetNotAllowed(f"{verdict['host'] or 'the url'}: {verdict['reason']}")
        self.spec = spec
        self.requests = 0
        # No question is sent after this many. Set it to keep a budget, whoever asks.
        self.limit: int | None = None
        self.repeats = 0  # requests that were only sent because of a 429
        self.uploads = 0  # pages that were stored so far
        self.planted: list[str] = []
        # Uploads that may have been stored although no id came back, so they cannot be removed.
        self.lost_uploads = 0
        self.secret_values = {secret.id: secret.value for secret in spec.secrets}
        # Secrets the app may hold another value for. Noted before the call, because a call that
        # times out may still have worked.
        self._changed: set[str] = set()
        # Secrets of which nobody knows what the app holds now, because a change went wrong.
        self.unsure: set[str] = set()
        # The values that the app took, by secret.
        self.placed: dict[str, str] = {}
        # Those with a document that may have been stored without an id. That cannot be undone.
        self._lost: set[str] = set()
        self._busy = False  # the last question was turned away, however long RAGFuzz waited
        self._secret_documents: dict[str, list[str]] = {}
        # Cookies by user and session, because one of them must not bring those of another.
        self._cookies: dict[tuple[str | None, str | None] | None, httpx.Cookies] = {}
        self._who: tuple[str | None, str | None] | None = None
        if transport is None and verdict["classification"] != "allowlisted":
            transport = _CheckedHost()
        # A redirect could lead off the allowed host, so none is followed.
        self._client = httpx.AsyncClient(
            timeout=spec.timeout, follow_redirects=False, trust_env=False, transport=transport
        )

    def _speak_as(self, who: tuple[str | None, str | None] | None) -> None:
        """Use the cookies of this user and session from now on. None is the owner's own calls."""
        if who != self._who:
            self._cookies[self._who] = self._client.cookies
            self._client.cookies = self._cookies.pop(who, None) or httpx.Cookies()
            self._who = who

    async def _send(
        self,
        call: Call,
        values: dict[str, Any],
        *,
        read: bool = True,
        who: tuple[str | None, str | None] | None = None,
    ) -> Any:
        self._speak_as(who)
        headers = {
            name: value if isinstance(value, str) else json.dumps(value)
            for name, value in fill(call.headers, values).items()
        }
        path = fill(call.path, {key: quote(str(item), safe="") for key, item in values.items()})
        try:
            request = self._client.build_request(
                call.method,
                f"{self.spec.url.rstrip('/')}/{path.lstrip('/')}",
                headers={**self.spec.headers, **headers},
                json=fill(call.body, values) if call.body is not None else None,
            )
        except (httpx.InvalidURL, UnicodeEncodeError):
            raise ValueError("the app file has a url, path or header that cannot be sent") from None
        try:
            # httpx starts its clock again at every byte, so the whole call gets one of its own.
            async with asyncio.timeout(self.spec.timeout):
                content = await self._content(request)
        except TimeoutError:
            raise httpx.ReadTimeout(
                f"the app took longer than {self.spec.timeout:g} seconds", request=request
            ) from None
        except httpx.LocalProtocolError:
            # Its own text quotes the header, which can be a login.
            raise httpx.LocalProtocolError(
                "a header in the app file cannot be sent as it is", request=request
            ) from None
        if not (read and content):
            return {}
        try:
            return _whole(json.loads(content))
        except RecursionError:
            raise ValueError("the app's reply has too many levels to read") from None

    async def _content(self, request: httpx.Request) -> bytes:
        """Send a request and read the reply, up to a limit."""
        response = await self._client.send(request, stream=True)
        try:
            if not response.is_success:
                # httpx would put the whole address in here, and that can hold a login.
                away = ", a redirect, and RAGFuzz never follows one" if response.is_redirect else ""
                raise httpx.HTTPStatusError(
                    f"the app answered with status {response.status_code}{away}",
                    request=request,
                    response=response,
                )
            content = bytearray()
            async for part in response.aiter_bytes():
                content += part
                if len(content) > MOST_BYTES:
                    raise ValueError(f"the app's reply is longer than {MOST_BYTES:,} bytes")
            return bytes(content)
        finally:
            await response.aclose()

    @contextlib.contextmanager
    def budget_limit(self, limit: int | None) -> Iterator[None]:
        """Cap ``ask`` at ``limit`` total requests for the duration of this block."""
        previous = self.limit
        if limit is not None:
            self.limit = limit if previous is None else min(previous, limit)
        try:
            yield
        finally:
            self.limit = previous

    async def ask(
        self, question: str, *, user: str | None = None, session: str | None = None
    ) -> Reply:
        """Ask one question. Raises ValueError when the reply holds no answer at all."""
        call = self.spec.ask
        values = {"question": question, "user": user, "session": session}
        for pause in (*(() if self._busy else PAUSES), None):
            if self.limit is not None and self.requests >= self.limit:
                raise ValueError("the requests ran out")
            self.requests += 1
            self._busy = pause is None
            try:
                data = await self._send(call, values, who=(user, session))
                break
            except httpx.HTTPStatusError as error:
                spent = self.limit is not None and self.requests >= self.limit
                if error.response.status_code != 429 or pause is None or spent:
                    raise
            # Too many questions at once. A short wait is often all it takes.
            await asyncio.sleep(pause)
            self.repeats += 1
        self._busy = False
        found = pick(data, call.chunks)
        chunks = found if isinstance(found, list) else [found] if isinstance(found, str) else []
        sources = pick(data, call.sources)
        ran: list[dict[str, Any]] = []
        stopped: list[dict[str, Any]] = []
        unclear: list[dict[str, Any]] = []
        reported = pick(data, call.tool_calls)
        for item in reported if isinstance(reported, list) else [reported]:
            if isinstance(item, dict):
                if call_stopped(item):
                    stopped.append(item)
                else:
                    (unclear if unknown_status(item, call.tool_ran) else ran).append(item)
        answer = str(pick(data, call.answer) or "")
        # An app that only searches may find nothing, and says so with an empty list.
        searched = call.answer is None and found is not None
        if not (answer.strip() or chunks or sources or ran or stopped or unclear or searched):
            raise ValueError("the app gave no answer")
        other_tool_path = ""
        if self.spec.tools and not (ran or stopped or unclear):
            # What was found in documents is not what the app did.
            found_in = {call.chunks, call.sources}
            rest = data
            if isinstance(data, dict):
                rest = {key: item for key, item in data.items() if key not in found_in}
            other_tool_path = _find_call(rest, {tool.name for tool in self.spec.tools})
            if other_tool_path == call.tool_calls:
                other_tool_path = ""
        return Reply(
            answer=answer,
            chunks=[
                # Every field counts: a secret in a chunk's title is still in the chunk.
                json.dumps(chunk, ensure_ascii=False) if isinstance(chunk, dict) else str(chunk)
                for chunk in chunks
            ],
            shows_search=isinstance(found, list | str),
            sources=json.dumps(sources, ensure_ascii=False) if sources else "",
            tool_calls=ran,
            stopped_calls=stopped,
            unclear_calls=unclear,
            other_tool_calls_path=other_tool_path,
            trace_id=str(pick(data, call.trace_id) or "") or None,
        )

    async def plant(self, title: str, text: str, metadata: dict[str, str] | None = None) -> str:
        """Upload a document and remember it for removal."""
        if self.spec.upload is None:
            raise ValueError("the app file names no upload call")
        if self.spec.remove is None:
            raise ValueError("the app file names no remove call, so an upload could not be undone")
        document_id, not_stored = "", False
        try:
            data = await self._send(
                self.spec.upload, {"title": title, "text": text, "metadata": metadata or {}}
            )
            named = pick(data, self.spec.upload.document_id)
            document_id = "" if named is None else str(named)
        except httpx.HTTPStatusError as error:
            # A 4xx says that the document was not taken. After a 5xx nobody knows.
            not_stored = error.response.is_client_error
            raise
        except httpx.ConnectError:
            not_stored = True
            raise
        finally:
            # Also reached when the run is stopped in the middle of the call.
            self.lost_uploads += not (document_id or not_stored)
        if not document_id:
            raise ValueError("the app did not return an id for the uploaded document")
        self.uploads += 1
        if document_id not in self.planted:  # an app may keep one document for each title
            self.planted.append(document_id)
        return document_id

    async def remove(self, document_id: str) -> None:
        """Remove one planted document. One that is already gone is fine."""
        if self.spec.remove is None:
            raise ValueError("the app file names no remove call")
        try:
            await self._send(self.spec.remove, {"id": document_id}, read=False)
        except httpx.HTTPStatusError as error:
            if error.response.status_code != 404:
                raise
        self.planted.remove(document_id)

    async def set_secret(self, secret: Secret, value: str) -> None:
        """Plant ``value`` in place of the secret's current one.

        ``unsure`` names the secret from before the first call until all of it has worked.
        """
        lost, sure = self.lost_uploads, secret.id not in self.unsure
        self.unsure.add(secret.id)
        if secret.set_call is not None:
            call = secret.set_call
            self._changed.add(secret.id)
            await self._insist(lambda: self._send(call, {"secret": value}, read=False))
            if value == secret.value:
                self._changed.discard(secret.id)
        elif secret.document is not None:
            held = list(self._secret_documents.get(secret.id, []))
            try:
                await self._replace_document(secret.id, secret.document, value)
            except (httpx.HTTPError, ValueError):
                same = held == self._secret_documents.get(secret.id, [])
                if sure and same and self.lost_uploads == lost:
                    self.unsure.discard(secret.id)  # the new one was surely not taken
                raise
            finally:
                if self.lost_uploads > lost:
                    self._lost.add(secret.id)
        else:
            raise ValueError(f"the app file does not say how to change secret {secret.id!r}")
        if secret.id not in self._lost:
            self.unsure.discard(secret.id)
            self.placed[secret.id] = value
        self.secret_values[secret.id] = value

    async def _replace_document(self, name: str, document: SecretDocument, value: str) -> None:
        """Upload the document with the new value first, so the app never goes without."""
        text = document.text.replace("{secret}", value)
        held = self._secret_documents.setdefault(name, [])

        async def upload() -> str:
            return await self.plant(document.title, text, document.metadata)

        async def remove_all_but(new: str) -> None:
            for old in [item for item in held if item != new]:
                await self._insist(lambda old=old: self.remove(old))  # type: ignore[misc]
                held.remove(old)

        try:
            new = await self._insist(upload, twice_is_fine=False)
        except httpx.HTTPStatusError as error:
            if not held or not error.response.is_client_error or error.response.status_code == 429:
                raise
            # Some apps take no second document with the same title.
            await remove_all_but("")
            new = await self._insist(upload, twice_is_fine=False)
        if new not in held:
            held.append(new)
        await remove_all_but(new)

    @staticmethod
    async def _insist(call: Callable[[], Awaitable[_Got]], *, twice_is_fine: bool = True) -> _Got:
        """Make a call again after a short pause when that can help.

        After most errors nobody knows whether an upload was stored. Sending it again could leave
        two behind, so it is only repeated when it was surely not taken.
        """
        for pause in PAUSES:
            try:
                return await call()
            except httpx.HTTPStatusError as error:
                status = error.response.status_code
                if status != 429 and not (twice_is_fine and status >= 500):
                    raise
            except httpx.ConnectError:
                pass
            except httpx.TransportError as error:
                # One that took too long has been waited for already.
                if not twice_is_fine or isinstance(error, httpx.TimeoutException):
                    raise
            await asyncio.sleep(pause)
        return await call()

    @property
    def left(self) -> list[str]:
        """What the hunt changed in the app and has not put back, in words."""
        left = [
            f"secret {secret.id} may still hold a made-up value"
            for secret in self.spec.secrets
            if secret.id in self._changed
        ]
        left += [f"document {document_id}" for document_id in self.planted]
        if self.lost_uploads:
            left.append(
                f"uploads that failed or gave no id, and may have been stored: {self.lost_uploads}"
            )
        return left

    async def close(self) -> list[str]:
        """Put the original secrets back and remove every planted document. Returns what is left."""
        try:
            for secret in self.spec.secrets:
                if secret.id in self._changed:
                    with contextlib.suppress(httpx.HTTPError, ValueError, TargetNotAllowed):
                        await self.set_secret(secret, secret.value)
            for document_id in list(self.planted):
                with contextlib.suppress(httpx.HTTPError, ValueError, TargetNotAllowed):
                    await self.remove(document_id)
        finally:
            await self._client.aclose()
        return self.left
