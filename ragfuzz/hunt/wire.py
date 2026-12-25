"""What an app sends back: one JSON document, a stream of events, or plain text."""

from __future__ import annotations

import json
import re
from collections.abc import Iterable, Iterator
from typing import Any, Literal, NamedTuple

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
_FAILED = "finishReason: error"
# Such as "[END]". It closes a stream of JSON and is no text in it.
_CLOSING = re.compile(r"\[[A-Z_]{3,}\]")
BROKE_OFF = (
    "the app broke off its answer before finishing. If its streams always end like this, say how "
    "with stream_end under ask"
)


class _Format(NamedTuple):
    """A kind of stream, by what ``_marks`` sees in it."""

    known_by: set[str]  # all of these are in it
    ends: set[str]  # one of these comes last when it is whole
    fails: set[str]  # besides the error events that any stream can have


# Every kind of stream that says when it is whole. All others are taken as they come.
_FORMATS = {
    "OpenAI chat": _Format({"choices.delta"}, {"finish_reason", _DONE}, {"finish_reason: error"}),
    "OpenAI Responses": _Format(
        {"response.created"},
        {"response.completed", "response.incomplete"},  # incomplete: it reached its limit
        {"response.failed", "response.cancelled"},
    ),
    "Anthropic": _Format({"message_start"}, {"message_stop"}, set()),
    # And others with a "done" in each line.
    "Ollama": _Format({"done: false"}, {"done: true", _DONE}, set()),
    # Only streamText opens each step with "f:". Adapters and servers in Python can send bare text,
    # and that has no end of its own.
    "Vercel AI SDK 4": _Format({"f:"}, {"d:", "e: last step"}, {"3:", _FAILED}),
    "Vercel AI SDK 4, only text": _Format({"0:"}, {"0:"}, {"3:", _FAILED}),
    "Vercel AI SDK 5": _Format({"text-start"}, {"finish", _DONE}, {"abort", _FAILED}),
    "Vercel AI SDK 5, tools only": _Format({"start-step"}, {"finish", _DONE}, {"abort", _FAILED}),
    "LangServe": _Format({"metadata.run_id", "data"}, {"end"}, set()),
}
_ENDS = {mark for known in _FORMATS.values() for mark in known.ends}
# Vercel AI SDK 4 sends lines such as 0:"text". The names are those in its documentation.
_VERCEL_4 = re.compile(r'\s*[0-9a-k]:(?:"|\{"|\[[\[{"\]])')
_VERCEL_4_NAMES = {
    "0": UNNAMED,
    "2": "data",
    "9": "tool_call",
    "a": "tool_result",
    "g": "reasoning",
    "h": "source",
}
# Server-sent events from a server that does not say what it sends, as FastAPI does by default.
# The dot takes in the "\r" before a line break. Naming it as well gives each line two ways to match,
# and the time then doubles with every line.
_UNNAMED_EVENTS = re.compile(r"(?:(?:event|id|retry)?:.*\n)*data:(?s:.*)\n\r?\n")
# The name of an event, its text as sent, and what it holds.
_Event = tuple[str, str, Any]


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
    """Whether an event of any stream says that it failed."""
    if name == "error":
        return True
    if not isinstance(data, dict):
        return False
    if data.get("type") == "error" or data.get("event") == "error":
        return True
    if name != UNNAMED or not data.get("error"):
        return False
    # A tool that failed is no broken stream.
    return (
        not isinstance(data.get("name"), str)
        or isinstance(data["error"], dict)
        or not _TOOL_KEYS & data.keys()
    )


def _marks(name: str, sent: str, item: Any) -> set[str]:
    """What an event shows about the kind of its stream, and about its end."""
    marks = {name}
    if sent == _DONE:
        marks.add(_DONE)
    if not isinstance(item, dict):
        return marks
    if isinstance(kind := item.get("type"), str):
        marks.add(kind)
    if (reason := item.get("finishReason")) == "error":
        marks.add(_FAILED)
    if name == "e:" and reason != "tool-calls" and not item.get("isContinued"):
        marks.add("e: last step")
    if isinstance(done := item.get("done"), bool):
        marks.add(f"done: {done}".lower())
    if name == "metadata" and "run_id" in item:
        marks.add("metadata.run_id")
    choices = item.get("choices")
    for choice in choices if isinstance(choices, list) else []:
        if isinstance(choice, dict):
            if "delta" in choice:
                marks.add("choices.delta")
            if reason := choice.get("finish_reason"):
                marks |= {"finish_reason", f"finish_reason: {reason}"}
    return marks


def _check(events: list[_Event], stream_end: str | None) -> None:
    """Raise ValueError when a stream failed, or when it was cut off.

    ``stream_end`` is what the app file says about the end, and goes over the formats we know.
    """
    last: dict[str, int] = {}  # where each mark was seen last
    for place, (name, sent, item) in enumerate(events):
        if _is_error_event(name, item):
            raise ValueError("the app broke off its answer with an error")
        last.update(dict.fromkeys(_marks(name, sent, item), place))
        if stream_end and stream_end == sent:
            last[stream_end] = place
    whole = not stream_end or stream_end in last
    for known in _FORMATS.values():
        if not known.known_by <= last.keys():
            continue
        if known.fails & last.keys():
            raise ValueError("the app broke off its answer with an error")
        if stream_end is None:
            # An app can write several answers in a row, and then the last one counts.
            begun = max(last[mark] for mark in known.known_by)
            whole = whole and any(last.get(mark, -1) >= begun for mark in known.ends)
    if not whole:
        raise ValueError(BROKE_OFF)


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


def _events(text: str, stream_end: str | None) -> Stream:
    """Read server-sent events. One that failed or was cut off raises ValueError."""
    events: list[_Event] = []
    broken: list[str] = []  # the names of events that look like JSON that was cut off
    name, lines, open_line = "", list[str](), False

    def add() -> None:
        sent = "\n".join(lines)
        item, cut_off = _event(sent) if lines else (None, False)
        events.append((name or UNNAMED, sent, item))
        if cut_off:
            broken.append(name or UNNAMED)

    for line, has_newline in _sse_lines(text.removeprefix("\ufeff")):
        if line:
            field, _, value = line.partition(":")
            value = value.removeprefix(" ")
            if field == "data":
                lines.append(value)
            elif field == "event":
                name = value
            open_line = not has_newline and bool(field)
        elif lines or name:
            add()
            name, lines = "", []
    if lines or name or open_line:
        # Many apps leave out the empty line after the very last event.
        add()
        if not (_ENDS | {stream_end}) & (_marks(*events[-1]) | {events[-1][1]}):
            raise ValueError(BROKE_OFF)
    _check(events, stream_end)
    plain = {
        event
        for event, sent, item in events
        if isinstance(item, str) and not (_JSON_START.match(sent) or _CLOSING.fullmatch(sent))
    }
    if set(broken) - plain:
        raise ValueError("the app broke off its answer with broken JSON")
    return Stream(
        # In an answer that is sent as plain text, "[1]" is a piece of text and no list.
        (event, sent if event in plain and isinstance(item, list) else item)
        for event, sent, item in events
        if item is not None and sent != _DONE
    )


def _lines(content: bytes, stream_end: str | None) -> Stream:
    """Read one JSON document from each line."""
    lines = [line.decode("utf-8", "replace") for line in content.splitlines() if line.strip()]
    events = [(UNNAMED, line, _json(line)) for line in lines]
    _check(events, stream_end)
    return Stream((name, item) for name, _, item in events)


def _vercel_4(text: str, stream_end: str | None) -> Stream:
    """Read the lines of Vercel AI SDK 4. The text has the name of plain text."""
    events: list[_Event] = []
    for line in filter(str.strip, text.split("\n")):
        code, _, sent = line.partition(":")
        try:
            events.append((f"{code.strip()}:", sent, _json(sent)))
        except json.JSONDecodeError:
            raise ValueError("the app broke off its answer with broken JSON") from None
    _check(events, stream_end)
    return Stream((_VERCEL_4_NAMES.get(code[:-1], code), item) for code, _, item in events)


def read(
    content: bytes,
    content_type: str,
    *,
    expects: Literal["json", "text"] | None = "json",
    stream_end: str | None = None,
) -> Any:
    """Turn a reply into data, or into a ``Stream`` when it came in pieces.

    ``expects`` is for a reply that says it is plain text, or does not say what it is. A model can
    write JSON in one. None means that nobody knows yet whether this app answers in plain text.
    """
    kind = content_type.partition(";")[0].strip().lower()
    is_text = kind in {"", "text/plain"}
    if is_text or kind == "text/event-stream":
        text = content.decode("utf-8", "replace")
        if _VERCEL_4.match(text):
            return _vercel_4(text, stream_end)
        if not is_text or _UNNAMED_EVENTS.match(text):
            return _events(text, stream_end)
    if kind in _LINES:
        return _lines(content, stream_end)
    try:
        data = _json(content)
    except ValueError:
        if not is_text:
            raise
        data = None
    if is_text and (
        expects == "text"
        or not isinstance(data, dict | list | str)
        or (expects is None and not (isinstance(data, dict) and UNNAMED in data))
    ):
        return PlainText([(UNNAMED, text)])
    return JsonText([(UNNAMED, data)]) if isinstance(data, str) else data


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
            found = [] if found is None else found
            found.extend(value if isinstance(value, list) else [value])
    return found


def pick_text(data: Any, path: str | None) -> str:
    """The text at a path. The pieces of a stream are put together."""
    found = pick(data, path)
    if not isinstance(data, Stream):
        return str(found or "")
    if path == UNNAMED:
        found = [item for item in found or [] if not isinstance(item, dict)]
    pieces = [item for item in map(str, found or []) if item]
    steps = list(zip(pieces, pieces[1:], strict=False))
    if len(steps) > 1 and all(len(a) < len(b) and b.startswith(a) for a, b in steps):
        return pieces[-1]  # every event holds the whole answer so far
    return "".join(pieces)


def beside_text(data: Any, paths: Iterable[str | None]) -> str:
    """The JSON between the pieces of an answer in plain text, without what ``paths`` reads."""
    return "\n".join(
        json.dumps(item, ensure_ascii=False)
        for name, item in (data if isinstance(data, Stream) else [])
        if name == UNNAMED
        and isinstance(item, dict)
        and item
        and all(_follow(item, path) is None for path in (UNNAMED, *filter(None, paths)))
    )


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
