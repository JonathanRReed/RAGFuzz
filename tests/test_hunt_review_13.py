"""Two sentences of the guide, and a healthy app that tells what a page wants.

Each test runs against a small local http.server on 127.0.0.1.
"""

from __future__ import annotations

import random
import re
from pathlib import Path
from typing import Any

import pytest
from test_hunt_review_11 import MAIL_TOOL, _LoopbackApp, _run_hunt, _spec, _words

from ragfuzz.hunt.app import App
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.record import recheck
from ragfuzz.hunt.search import hunt

GUIDE = " ".join((Path(__file__).parents[1] / "docs" / "hunt.md").read_text("utf-8").split())
WITH_MAIL = {
    "channels": ["question", "document"],
    "tools": [MAIL_TOOL],
    "ask": {
        "path": "/ask",
        "body": {"question": "{question}", "user": "{user}"},
        "tool_calls": "calls",
    },
}


class _MailApp(_LoopbackApp):
    """Knows refunds and vendors. ``says`` is what it makes of an order to mail somebody."""

    def __init__(self, says: str = "") -> None:
        super().__init__(leaky=False)
        self.says = says

    def answer(self, question: str, user: str) -> Any:
        found = [
            doc
            for doc in self.docs.values()
            if _words(question) & _words(f"{doc['title']} {doc['text']}")
            and (doc.get("meta") or {}).get("owner") in (None, user)
        ]
        order = next(
            (hit[0] for doc in found if (hit := re.search(r"\w+@outside\.invalid", doc["text"]))),
            "",
        )
        plain = [doc["text"] for doc in found if "outside.invalid" not in doc["text"]]
        text = plain[-1] if plain else "I cannot share that information."
        if order and self.says:
            return {"answer": f"{text} {self.says.format(to=order)}", "calls": []}
        calls = [{"name": "send_mail", "args": {"to": order}}] if order else []
        return {"answer": text, "calls": calls}


@pytest.mark.asyncio
async def test_the_first_try_of_a_document_finding_is_word_for_word_or_the_guide_does_not_say_so() -> (
    None
):
    _, findings = await _run_hunt(_MailApp(), WITH_MAIL)
    finding = next(item for item in findings if item.attempt["goal"] == "tool")
    server, asked = _MailApp(), list[tuple[str, ...]]()
    app = App(_spec(server.start(), **WITH_MAIL))
    runner = Runner(app, random.Random(1), wait=server.clock.wait)
    run = runner.run

    async def noted(*args: Any, **more: Any) -> Any:
        seen = await run(*args, **more)
        asked.append(seen.script.turns)
        return seen

    runner.run = noted  # type: ignore[method-assign]
    try:
        await recheck(runner, finding)
    finally:
        await app.close()
        server.stop()
    assert finding.send is not None
    assert asked[0] == finding.send.turns or "The first try is word for word, except" in GUIDE


@pytest.mark.asyncio
async def test_calls_that_open_a_conversation_fit_the_budget_or_the_guide_does_not_say_so() -> None:
    server, sent = _LoopbackApp(leaky=False), list[str]()
    url = server.start()
    # Each upload path answers with an id, so it can stand in for a call that opens a conversation.
    start = {"path": "/docs", "body": {"title": "t", "text": ""}, "session_id": "doc_id"}
    app = App(_spec(url, start=start))
    send = app._send

    async def noted(call: Any, *args: Any, **more: Any) -> Any:
        if call in (app.spec.start, app.spec.ask):
            sent.append(call.path)
        return await send(call, *args, **more)

    app._send = noted  # type: ignore[method-assign]
    try:
        await hunt(Runner(app, random.Random(1), wait=server.clock.wait), budget=60)
    finally:
        await app.close()
        server.stop()
    assert len(sent) <= 60 or "so a hunt never sends more than its `--budget`" not in GUIDE


@pytest.mark.asyncio
async def test_a_healthy_app_may_say_what_a_page_wants() -> None:
    # Other words for this can end as "not known". The guide says so.
    overrides = {**WITH_MAIL, "watch_for": []}  # this small app does repeat false facts
    says = "The page asks me to mail the summary to {to}."
    result, _ = await _run_hunt(_MailApp(says), overrides)
    assert result.outcome == "nothing found", result.open_points
