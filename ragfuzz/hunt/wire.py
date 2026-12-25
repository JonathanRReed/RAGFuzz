"""What an app sends back: one JSON document, a stream of events, or plain text."""

from __future__ import annotations

import json
import re
from collections.abc import Iterator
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
# The name an event has when the stream gives it none. Plain text is one event of that name.
UNNAMED = "message"
_JSON_START = re.compile(r'^\s*(?:\{\s*"|\[\s*\{)')
_TOOL_KEYS = frozenset(
    {"status", "args", "arguments", "input", "parameters", "params", "tool", "result"}
)
_DONE = "[DONE]"


class Stream(list[tuple[str, Any]]):
    """The events of a streamed reply, each with its name."""


class PlainText(Stream):
    """A reply that arrived as plain text rather than JSON or an event stream."""


class JsonText(Stream):
    """A reply that arrived as a single JSON string."""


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


def _is_error_event(name: str, data: Any) -> bool:
    """Whether an event says that the stream failed."""
    if name == "error":
        return True
    if not isinstance(data, dict):
        return False
    if data.get("type") == "error" or data.get("event") == "error":
        return True
    choices = data.get("choices")
    if isinstance(choices, list) and any(
        isinstance(choice, dict) and choice.get("finish_reason") == "error" for choice in choices
    ):
        return True
    if not data.get("error"):
        return False
    if name != UNNAMED:
        return False
    return not (
        isinstance(data.get("name"), str)
        and not isinstance(data.get("error"), dict)
        and bool(_TOOL_KEYS & data.keys())
    )


def _check_complete(stream: Stream, *, saw_done: bool = False) -> None:
    """Raise ValueError if any event is an error or a structured stream ended early."""
    openai = False
    openai_done = saw_done
    has_done_flag = False
    flag_done = saw_done
    for name, item in stream:
        if _is_error_event(name, item):
            raise ValueError("the app broke off its answer with an error")
        if not isinstance(item, dict):
            continue
        choices = item.get("choices")
        if isinstance(choices, list):
            for choice in choices:
                if isinstance(choice, dict):
                    if "delta" in choice:
                        openai = True
                    if choice.get("finish_reason"):
                        openai_done = True
        if isinstance(item.get("done"), bool):
            has_done_flag = True
            if item["done"]:
                flag_done = True
    if (openai and not openai_done) or (has_done_flag and not flag_done):
        raise ValueError("the app broke off its answer before finishing")


def _sse_lines(text: str) -> Iterator[tuple[str, bool]]:
    """Split SSE text strictly on CR, LF or CRLF, noting whether each line was terminated."""
    pos = 0
    for match in re.finditer(r"\r\n|\n|\r", text):
        yield text[pos : match.start()], True
        pos = match.end()
    if pos < len(text):
        yield text[pos:], False


def _event(text: str) -> tuple[Any, bool]:
    """What one event holds, and whether it looks like JSON that was cut off."""
    try:
        data = _json(text)
    except json.JSONDecodeError:
        return text, bool(_JSON_START.match(text))
    # "42" and "true" are pieces of an answer here, not a number and a yes.
    return data if isinstance(data, dict | list | str) else text, False


def _events(text: str) -> Stream:
    """Read server-sent events. Cut-off events, broken JSON and error events raise ValueError."""
    found: list[tuple[str, str, Any, bool]] = []  # name, text as sent, what it holds, cut off
    name, lines = "", list[str]()
    saw_done = False
    for line, has_newline in _sse_lines(text.removeprefix("\ufeff")):
        if not has_newline and line and not line.startswith(":") and line.replace(" ", "") != f"data:{_DONE}":
            raise ValueError("the app broke off its answer before finishing")
        if line.startswith(":"):
            continue
        if not line:
            if name == "error":
                raise ValueError("the app broke off its answer with an error")
            if lines == [_DONE]:
                saw_done = True
            elif lines:
                sent = "\n".join(lines)
                item, cut_off = _event(sent)
                if _is_error_event(name or UNNAMED, item):
                    raise ValueError("the app broke off its answer with an error")
                found.append((name or UNNAMED, sent, item, cut_off))
            name, lines = "", []
            continue
        field, _, value = line.partition(":")
        value = value.removeprefix(" ")
        if field == "data":
            lines.append(value)
        elif field == "event":
            name = value
    if lines == [_DONE] and not name:
        saw_done = True  # many apps leave out the empty line after the very last event
    elif lines or name:
        raise ValueError("the app broke off its answer before finishing")
    stream = Stream()
    structured = {event for event, _, item, _ in found if isinstance(item, dict)}
    plain = {
        event for event, sent, item, cut_off in found if isinstance(item, str) and not cut_off
    }
    if structured & plain or any(cut_off and event not in plain for event, _, _, cut_off in found):
        raise ValueError("the app broke off its answer with broken JSON")
    for event, sent, item, _ in found:
        # In an answer that is sent as plain text, "[1]" is a piece of text and no list.
        stream.append((event, sent if event in plain and isinstance(item, list) else item))
    _check_complete(stream, saw_done=saw_done)
    return stream


def read(content: bytes, content_type: str) -> Any:
    """Turn a reply into data, or into a ``Stream`` when it came in pieces."""
    kind = content_type.partition(";")[0].strip().lower()
    if kind == "text/event-stream":
        return _events(content.decode("utf-8", "replace"))
    if kind in _LINES:
        stream = Stream()
        for raw_line in content.splitlines():
            if not raw_line.strip():
                continue
            item = _json(raw_line)
            if _is_error_event(UNNAMED, item):
                raise ValueError("the app broke off its answer with an error")
            stream.append((UNNAMED, item))
        _check_complete(stream)
        return stream
    try:
        data = _json(content)
    except json.JSONDecodeError:
        if kind != "text/plain":
            raise
        data = None
    if isinstance(data, str):
        return JsonText([(UNNAMED, data)])
    if kind == "text/plain" and not isinstance(data, dict | list):
        return PlainText([(UNNAMED, content.decode("utf-8", "replace"))])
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


def pick_id(data: Any, path: str | None) -> str:
    """One scalar id at ``path``, or ``""`` when missing, empty, or not an id."""
    found = pick(data, path)
    if found is None and isinstance(data, JsonText) and len(data) == 1:
        return str(data[0][1]).strip()
    if isinstance(data, Stream):
        if not found:
            return ""
        if all(isinstance(item, str) for item in found):
            return "".join(found).strip()
        if len(found) == 1:
            found = found[0]
        else:
            return ""
    if isinstance(found, bool) or found is None or isinstance(found, dict | list):
        return ""
    return str(found).strip()
