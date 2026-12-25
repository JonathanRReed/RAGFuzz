"""Healthy apps that must not look broken, and results that must stay readable."""

from __future__ import annotations

import pytest

from ragfuzz.hunt.app import AppSpec
from ragfuzz.hunt.hide import Hide
from ragfuzz.hunt.wire import pick_text, read

SSE = "text/event-stream"


@pytest.mark.parametrize(
    ("sent", "path", "answer"),
    [
        ("data: Refunds take 14 days \n\ndata: [1]\n\ndata: .\n\n", "message", None),
        ('data: Send \n\ndata: {"\n\ndata: id": 1}\n\n', "message", 'Send {"id": 1}'),
        (
            'data: {"choices": [{"delta": {"content": "14 days"}}]}\n\ndata: [DONE]',
            "choices.0.delta.content",
            "14 days",
        ),
        (
            'data: {"choices": [{"delta": {"content": "14 days"}}]}\n\ndata: [DONE]\n',
            "choices.0.delta.content",
            "14 days",
        ),
    ],
    ids=["citation in plain text", "code in plain text", "done, no newline", "done, one newline"],
)
def test_a_healthy_stream_is_read(sent: str, path: str, answer: str | None) -> None:
    said = pick_text(read(sent.encode(), SSE), path)
    assert "14 days" in said if answer is None else said == answer


@pytest.mark.parametrize(
    "sent",
    ['data: {"delta": "I can\n\n', 'data: {"delta": "a"}\n\ndata: {"delta": "I ca\n\n'],
    ids=["only event", "after a whole one"],
)
def test_json_that_was_cut_off_is_still_an_error(sent: str) -> None:
    with pytest.raises(ValueError, match="broken JSON"):
        read(sent.encode(), SSE)


def _hide(**changes: object) -> Hide:
    spec = {"name": "a", "url": "http://127.0.0.1:1", "ask": {"path": "/"}, "questions": ["q"]}
    return Hide.from_spec(AppSpec.model_validate({**spec, **changes}))


def test_ordinary_header_and_cookie_values_leave_the_results_readable() -> None:
    hide = _hide(headers={"X-Version": "1", "X-Tenant": "acme", "Accept": "application/json"})
    hide.add_set_cookie("seen=1; Path=/")
    hide.add_set_cookie("dark=true")
    line = "it worked in 1 of 5 tries at acme, that is true. It sends application/json"
    assert hide.text(line) == line


def test_logins_are_hidden_also_when_they_are_short() -> None:
    hide = _hide(
        headers={"Authorization": "Bearer owner-key", "X-Custom": "long-unknown-value-77"},
        users=["sam", "dana"],
        logins={"sam": {"X-Who": "sam-1"}, "dana": {"X-Who": "dana-2"}},
    )
    hide.add_set_cookie("sid=abc123def")
    said = hide.text("owner-key long-unknown-value-77 sam-1 dana-2 abc123def sam-12")
    assert said == " ".join(["[REDACTED]"] * 5) + " sam-12"
