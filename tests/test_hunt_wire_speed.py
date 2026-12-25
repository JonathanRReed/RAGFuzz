"""A reply must not keep the hunt busy for ever. No request timeout helps, because it is here already.

The time limits are far above what this takes, which is well under a second for each.
"""

from __future__ import annotations

import subprocess
import sys

import pytest

from ragfuzz.hunt.wire import PlainText, Stream, pick, read


@pytest.mark.parametrize("line", ["id: 7", "event: a", "retry: 5", ": still there"])
def test_a_plain_reply_with_many_event_lines_is_read_in_time(line: str) -> None:
    # In a process of its own, because the old pattern would never come back.
    code = (
        "from ragfuzz.hunt.wire import PlainText, read\n"
        f"reply = read({line!r}.encode() + b'\\r\\n', 'text/plain')\n"
        f"assert isinstance(read(({line!r}.encode() + b'\\r\\n') * 50_000, 'text/plain'), type(reply))"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


@pytest.mark.parametrize("end", ["\n", "\r\n"])
def test_event_lines_before_the_data_still_make_a_stream(end: str) -> None:
    lines = ["event: part", "id: 7", "retry: 5", ": still there", "data: hello", "", ""]
    text = end.join(lines).encode()
    assert type(read(text, "text/plain")) is Stream
    assert type(read(text.replace(b"data", b"date"), "text/plain")) is PlainText


def test_picking_from_a_stream_of_many_small_events_does_not_copy_the_list_each_time() -> None:
    code = (
        "from ragfuzz.hunt.wire import pick, read\n"
        "stream = read(b'data: {\"m\": \"a\"}\\n\\n' * 300_000, 'text/event-stream')\n"
        "assert len(pick(stream, 'm')) == 300_000"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)
    # The list that an event holds is still taken apart, and never changed.
    first = {"m": ["a", "b"]}
    stream = Stream([("message", first), ("message", {"m": "c"})])
    assert pick(stream, "m") == ["a", "b", "c"]
    assert first == {"m": ["a", "b"]}
    assert pick(stream, "other") is None
