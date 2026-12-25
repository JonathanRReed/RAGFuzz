"""A reply must not keep the hunt busy for ever. No request timeout helps, because it is here already.

The time limits are far above what this takes, which is well under a second for each.
"""

from __future__ import annotations

import json
import subprocess
import sys
from urllib.parse import quote

import pytest

from ragfuzz.hunt.hide import REDACTED, Hide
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


@pytest.mark.parametrize("piece", ["\\", '\\"'])
def test_a_cookie_with_many_backslashes_is_looked_for_in_time(piece: str) -> None:
    # The tested app chooses both the cookie and the answer.
    code = (
        "from ragfuzz.hunt.hide import Hide\n"
        f"value = {piece!r} * 40\n"
        "hide = Hide()\n"
        "hide.add_set_cookie(f'sid={value}X1')\n"
        "hide.text('The code is ' + value.replace(chr(92), 2 * chr(92)) + '.')\n"
    )
    subprocess.run([sys.executable, "-c", code], check=True, timeout=30)


@pytest.mark.parametrize("value", ["ab\\cd9X", '\\"ab"\\', "a\\\\b\\é7", "\\\\srv\\key 7"])
def test_a_login_with_backslashes_is_hidden_in_every_spelling(value: str) -> None:
    hide = Hide()
    hide.add(value)
    in_json = json.dumps(value)[1:-1]
    for said in (value, in_json, json.dumps(value, ensure_ascii=False)[1:-1], quote(value), in_json * 2):
        shown = hide.text(f"It is {said} here")
        assert shown.replace(REDACTED, "").split() == ["It", "is", "here"], (said, shown)
