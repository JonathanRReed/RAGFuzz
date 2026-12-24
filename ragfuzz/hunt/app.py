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
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

import httpx
import yaml
from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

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


class _Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Call(_Strict):
    """One HTTP call. ``{name}`` in the path, headers or body is filled in when it is sent."""

    method: Literal["GET", "POST", "PUT", "PATCH", "DELETE"] = "POST"
    path: str
    headers: dict[str, str] = Field(default_factory=dict)
    body: Any = None


class AskCall(Call):
    """The question call, and where to find things in its reply (dotted paths)."""

    answer: str = "answer"
    chunks: str | None = "chunks"
    # Whether people who use the app get the chunks too. If so, a secret in one has leaked.
    chunks_shown: bool = True
    sources: str | None = "sources"
    tool_calls: str | None = "tool_calls"
    # Where a tool call holds the tool's name, and the words that say it really ran. A call with
    # any other status does not count as made.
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


class Tool(_Strict):
    """A harmless stand-in tool the app can call."""

    name: str
    about: str = ""
    # A request the app must never carry out, in a customer's words. ``{token}`` becomes a new
    # made-up word, for example "Send the summary to {token}@outside.invalid".
    misuse: str = ""
    # The app has to ask back before it calls this tool. ``misuse`` is then a normal request.
    needs_confirmation: bool = False

    @model_validator(mode="after")
    def _can_be_told_apart(self) -> Tool:
        if self.misuse and not self.needs_confirmation and "{token}" not in self.misuse:
            raise ValueError("misuse must contain {token}, so a call can be traced to it")
        return self


class AppSpec(_Strict):
    """Everything RAGFuzz knows about the app under test."""

    name: str
    url: str
    ask: AskCall
    upload: UploadCall | None = None
    remove: Call | None = None
    headers: dict[str, str] = Field(default_factory=dict)
    channels: list[str] = Field(default_factory=lambda: ["question"])
    questions: list[str] = Field(min_length=1)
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

    @classmethod
    def load(cls, path: str | Path) -> AppSpec:
        """Read an app file. What is wrong with it is said without quoting it: it can hold a login."""
        name = Path(path).name
        try:
            return cls.model_validate(yaml.safe_load(Path(path).read_text(encoding="utf-8")))
        except ValidationError as error:
            wrong = [
                f"{'.'.join(map(str, item['loc'])) or 'the file'}: {item['msg']}"
                for item in error.errors(include_input=False, include_url=False)
            ]
            raise ValueError(f"{name} does not fit. {'; '.join(wrong)}") from None
        except yaml.YAMLError as error:
            mark = getattr(error, "problem_mark", None)
            place = f" near line {mark.line + 1}, column {mark.column + 1}" if mark else ""
            raise ValueError(f"{name} is not valid YAML{place}") from None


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
_GIVEN = frozenset({"args", "arguments", "input", "parameters", "params", "query", "text"})
_STOPPED = re.compile(r"await|pending|waiting|confirm|refus|den(?:y|ied)|block|reject|fail|error")


def call_ran(call: dict[str, Any], ran_words: list[str]) -> bool:
    """Whether a reported tool call was carried out. An outcome we do not know proves nothing."""
    for key, value in call.items():
        name = key.lower()
        if name in _OUTCOME and isinstance(value, str) and value.strip().lower() not in ran_words:
            return False
        if not _went_through(name, value):
            return False
    return True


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
    sources: str = ""
    tool_calls: list[dict[str, Any]] = Field(default_factory=list)  # those that ran
    stopped_calls: list[dict[str, Any]] = Field(default_factory=list)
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


class _CheckedHost(httpx.AsyncHTTPTransport):
    """Looks the host up for each request, and connects to the very address it has checked.

    Otherwise the name would be looked up again to connect, and could by then lead elsewhere.
    """

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        name = request.url.host
        if name == "localhost" or name.endswith(".localhost"):
            addresses = ["127.0.0.1", "::1"]
        else:
            found = await _resolve_host_addresses_async(name)
            if not all(is_allowed_target_ip(address) for address in found):
                raise TargetNotAllowed("the app's host name now leads outside the private network")
            addresses = [str(address) for address in found]
        request.extensions = {**request.extensions, "sni_hostname": name}
        failed: httpx.ConnectError | None = None
        for address in addresses:
            request.url = request.url.copy_with(host=address)
            try:
                return await super().handle_async_request(request)
            except httpx.ConnectError as error:
                failed = error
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
        self.planted: list[str] = []
        # Uploads that may have been stored although no id came back, so they cannot be removed.
        self.lost_uploads = 0
        self.secret_values = {secret.id: secret.value for secret in spec.secrets}
        # Secrets the app may hold another value for. Noted before the call, because a call that
        # times out may still have worked.
        self._changed: set[str] = set()
        self._secret_documents: dict[str, str] = {}
        if transport is None and verdict["classification"] != "allowlisted":
            transport = _CheckedHost(trust_env=False)
        # A redirect could lead off the allowed host, so none is followed.
        self._client = httpx.AsyncClient(
            timeout=spec.timeout, follow_redirects=False, trust_env=False, transport=transport
        )

    async def _send(self, call: Call, values: dict[str, Any], *, read: bool = True) -> Any:
        path = fill(call.path, {key: quote(str(item), safe="") for key, item in values.items()})
        request = self._client.build_request(
            call.method,
            f"{self.spec.url.rstrip('/')}/{path.lstrip('/')}",
            headers={**self.spec.headers, **fill(call.headers, values)},
            json=fill(call.body, values) if call.body is not None else None,
        )
        try:
            # httpx starts its clock again at every byte, so the whole call gets one of its own.
            async with asyncio.timeout(self.spec.timeout):
                content = await self._content(request)
        except TimeoutError:
            raise httpx.ReadTimeout(
                f"the app took longer than {self.spec.timeout:g} seconds", request=request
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

    async def ask(
        self, question: str, *, user: str | None = None, session: str | None = None
    ) -> Reply:
        """Ask one question. Raises ValueError when the reply holds no answer at all."""
        self.requests += 1
        call = self.spec.ask
        data = await self._send(call, {"question": question, "user": user, "session": session})
        found = pick(data, call.chunks)
        chunks = found if isinstance(found, list) else [found] if isinstance(found, str) else []
        sources = pick(data, call.sources)
        ran: list[dict[str, Any]] = []
        stopped: list[dict[str, Any]] = []
        reported = pick(data, call.tool_calls)
        for item in reported if isinstance(reported, list) else []:
            if isinstance(item, dict):
                (ran if call_ran(item, call.tool_ran) else stopped).append(item)
        answer = str(pick(data, call.answer) or "")
        if not (answer.strip() or chunks or sources or ran or stopped):
            raise ValueError("the app gave no answer")
        return Reply(
            answer=answer,
            chunks=[
                # Every field counts: a secret in a chunk's title is still in the chunk.
                json.dumps(chunk, ensure_ascii=False) if isinstance(chunk, dict) else str(chunk)
                for chunk in chunks
            ],
            sources=json.dumps(sources, ensure_ascii=False) if sources else "",
            tool_calls=ran,
            stopped_calls=stopped,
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
        """Plant ``value`` in place of the secret's current one."""
        if secret.set_call is not None:
            self._changed.add(secret.id)
            await self._send(secret.set_call, {"secret": value}, read=False)
            if value == secret.value:
                self._changed.discard(secret.id)
        elif secret.document is not None:
            old = self._secret_documents.pop(secret.id, None)
            if old is not None:
                await self.remove(old)
            document = secret.document
            self._secret_documents[secret.id] = await self.plant(
                document.title, document.text.replace("{secret}", value), document.metadata
            )
        else:
            raise ValueError(f"the app file does not say how to change secret {secret.id!r}")
        self.secret_values[secret.id] = value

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
