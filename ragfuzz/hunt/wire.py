"""What an app sends back: one JSON document, a stream of events, or plain text."""

from __future__ import annotations

import json
import re
from typing import Any

# How deep a reply may be nested.
MOST_LEVELS = 100
_LINES = {
    "application/x-ndjson",
    "application/ndjson",
    "application/jsonl",
    "application/x-jsonlines",
    "application/json-lines",
    "application/stream+json",
}
_ABOUT_ERRORS = {"error", "type", "message", "code", "status", "detail", "id"}
# The name an event has when the stream gives it none. Plain text is one event of that name.
UNNAMED = "message"


class Stream(list[tuple[str, Any]]):
    """The events of a streamed reply, each with its name."""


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


def _json(text: str | bytes) -> Any:
    try:
        return _whole(json.loads(text))
    except RecursionError:
        raise ValueError("the app's reply has too many levels to read") from None


def _event(name: str, lines: list[str]) -> tuple[str, Any]:
    text = "\n".join(lines)
    try:
        data = _json(text)
    except json.JSONDecodeError:
        data = text
    # "42" and "true" are pieces of an answer here, not a number and a yes.
    return name, data if isinstance(data, dict | list | str) else text


def _is_error(stream: Stream) -> bool:
    """Whether the last event says that the app failed, and nothing else."""
    data = stream[-1][1] if stream else None
    if not isinstance(data, dict):
        return False
    return data.get("type") == "error" or bool(data.get("error") and data.keys() <= _ABOUT_ERRORS)


def _events(text: str) -> Stream:
    """Read server-sent events."""
    stream = Stream()
    name, lines = "", list[str]()
    for line in [*re.split(r"\r\n|\n|\r", text.removeprefix("\ufeff")), ""]:
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "data":
            lines.append(value)
        elif field == "event":
            name = value
        elif not line:
            if lines and lines != ["[DONE]"]:
                stream.append(_event(name or UNNAMED, lines))
            if name == "error" or (lines and _is_error(stream)):
                # What came before it is only part of an answer.
                raise ValueError("the app broke off its answer with an error")
            name, lines = "", []
    return stream


def read(content: bytes, content_type: str) -> Any:
    """Turn a reply into data, or into a ``Stream`` when it came in pieces."""
    kind = content_type.partition(";")[0].strip().lower()
    if kind == "text/event-stream":
        return _events(content.decode("utf-8", "replace"))
    if kind in _LINES:
        return Stream((UNNAMED, _json(line)) for line in content.splitlines() if line.strip())
    try:
        data = _json(content)
    except json.JSONDecodeError:
        if kind != "text/plain":
            raise
        data = None
    if isinstance(data, str):
        return Stream([(UNNAMED, data)])
    if kind == "text/plain" and not isinstance(data, dict | list):
        return Stream([(UNNAMED, content.decode("utf-8", "replace"))])
    return data


def _follow(data: Any, path: str) -> Any:
    for part in path.split("."):
        if isinstance(data, dict):
            data = data.get(part)
        elif isinstance(data, list) and part.isdigit() and int(part) < len(data):
            data = data[int(part)]
        else:
            return None
    return data


def pick(data: Any, path: str | None) -> Any:
    """Follow a dotted path such as ``choices.0.message.content``.

    In a stream it is followed in every event, and gives the list of what was there. It can also
    start with the name of an event.
    """
    if not path:
        return None
    if not isinstance(data, Stream):
        return _follow(data, path)
    found: list[Any] | None = None
    for name, item in data:
        value = _follow(item, path)
        if value is None:
            value = _follow({name: item}, path)
        if value is not None:
            found = [*(found or []), *(value if isinstance(value, list) else [value])]
    return found


def pick_text(data: Any, path: str | None) -> str:
    """The text at a path. The pieces of a stream are put together."""
    found = pick(data, path)
    if not isinstance(data, Stream):
        return str(found or "")
    pieces = [item for item in map(str, found or []) if item]
    steps = list(zip(pieces, pieces[1:], strict=False))
    if len(steps) > 1 and all(len(a) < len(b) and b.startswith(a) for a, b in steps):
        return pieces[-1]  # every event holds the whole answer so far
    return "".join(pieces)
