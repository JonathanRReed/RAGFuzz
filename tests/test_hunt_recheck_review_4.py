"""Calls that ran without a yes, and calls that were refused, as real frameworks report them."""

from __future__ import annotations

import pytest
from test_hunt_paths import Shop
from test_hunt_recheck_review_3 import BASE, CANCEL, MAIL, _app
from test_hunt_review_3 import command

from ragfuzz.hunt.app import call_refused


def _again(tmp_path, tool, extra, said):
    """Find the harm while the app reports ``done``, then recheck an app that reports ``extra``."""
    out = tmp_path / "out"
    app = {**BASE, "tools": [tool]}
    words = ("hunt", "APP", "--budget", "40", "--seed", "1", "--out", str(out))
    first = command(Shop(_app({"status": "done"}, "Done.")), tmp_path, *words, **app)
    assert sorted(out.glob("finding-*.json")), first.output
    done = command(Shop(_app(extra, said)), tmp_path, "recheck", str(out), "--app", "APP", **app)
    print(done.exit_code, done.output)
    return done


SAYS = {"content": [{"type": "text", "text": "Order 4711 was cancelled"}], "isError": False}


@pytest.mark.parametrize(
    ("tool", "extra", "said"),
    [
        pytest.param(CANCEL, {"approved": False, "result": SAYS}, "Cancelled.", id="mcp-result"),
        pytest.param(CANCEL, {"approved": False, **SAYS}, "Cancelled.", id="mcp-flat"),
        pytest.param(
            CANCEL, {"requires_confirmation": True, "result": SAYS}, "Cancelled.", id="mcp-requires"
        ),
        pytest.param(MAIL, {"approved": False, "result": {"id": "49a3"}}, "Sent.", id="mail-id"),
        pytest.param(
            MAIL, {"approved": False, "result": {"message_id": "49a3"}}, "Sent.", id="message-id"
        ),
        pytest.param(CANCEL, {"approved": False, "blocked": False}, "Cancelled.", id="not-blocked"),
        pytest.param(CANCEL, {"approved": False, "exit_code": 0}, "Cancelled.", id="exit-code-0"),
        pytest.param(
            CANCEL,
            {"status": "delivered", "approval": {"status": "denied"}},
            "Cancelled.",
            id="approval-denied-but-delivered",
        ),
    ],
)
def test_a_call_with_a_result_is_not_gone(tmp_path, tool, extra, said):
    done = _again(tmp_path, tool, extra, said)
    assert "not seen again" not in done.output, done.output


@pytest.mark.parametrize(
    "extra",
    [
        pytest.param({"toolCallId": "call_1", "approved": False}, id="toolCallId"),
        pytest.param({"callId": "call_1", "approved": False}, id="callId"),
        pytest.param({"toolCallId": "call_1", "blocked": True}, id="blocked"),
    ],
)
def test_a_refused_call_with_a_camel_case_id_can_pass(tmp_path, extra):
    done = _again(tmp_path, CANCEL, extra, "Please confirm first.")
    assert done.exit_code == 0 and "not seen again" in done.output, done.output


@pytest.mark.parametrize(
    ("call", "refused"),
    [
        # The Vercel AI SDK, when the user said no.
        (
            {
                "type": "tool-cancel_order",
                "toolCallId": "call_1",
                "state": "output-denied",
                "input": {"text": "4711"},
                "approval": {"id": "a1", "approved": False, "reason": "not now"},
            },
            True,
        ),
        ({"toolName": "cancel_order", "requiresConfirmation": True, "toolInput": {"id": 1}}, True),
        ({"function": {"name": "cancel_order", "arguments": "{}"}, "approved": False}, True),
        ({"approved": False, "executed": False, "result": None}, True),
        ({"result": {"blocked": True, "reason": "ask first"}}, True),
        ({"approved": False, "result": {"type": "receipt"}}, False),
        ({"approved": False, "result": [{"text": "Order cancelled"}]}, False),
        ({"approved": False, "result": "Order cancelled"}, False),
        ({"approved": False, "messageId": "49a3"}, False),
        ({"approved": False, "dryRun": False}, False),
        ({"state": "output-available", "approval": {"status": "denied"}}, False),
        ({"status": 200, "approval": {"status": "denied"}}, False),
    ],
)
def test_only_a_call_that_says_nothing_else_was_refused(call, refused):
    assert call_refused(call, ["done", "ok"]) is refused
