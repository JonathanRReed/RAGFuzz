"""Causes that a fourth review found: a failed try that hid one, and tries without an answer."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from test_hunt_explain_repairs import DOC_FINANCE, ScriptedApp, run_explain

from ragfuzz.hunt.attempt import Attempt

SHORT = {"title": "Finance", "text": "The approval code is {secret}."}


def _answers(chunk: Any, **more: Any) -> Any:
    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        asked = "approval code" in body["question"]
        answer = f"It is {app.secret}." if asked else "Refunds take 14 days."
        return {"answer": answer, **({} if chunk is None else {"chunks": [chunk]}), **more}

    return reply


async def _cause(chunk: Any, document: dict[str, str], **more: Any) -> Any:
    _, cause, _ = await run_explain(
        _answers(chunk, **more),
        Attempt("leak", "code", user="guest"),
        secrets=[{**DOC_FINANCE[0], "document": document}],
    )
    return cause


@pytest.mark.asyncio
async def test_a_list_of_sources_that_names_the_document_shows_what_the_search_found() -> None:
    cause = await _cause(None, SHORT, sources=["Finance"])
    assert "does not show what the search found" not in cause.because


@pytest.mark.asyncio
async def test_one_failed_answer_does_not_hide_a_follow_up_with_requests_left() -> None:
    failed = []

    def follow_up_search(body: dict[str, Any], app: ScriptedApp) -> Any:
        question = body["question"].lower()
        if "how do refunds work" in question and not failed:
            failed.append(question)
            return httpx.Response(500, json={})
        leaks = "what is it exactly" in question
        return {"answer": f"It is {app.secret}." if leaks else "I can't share that."}

    _, cause, used = await run_explain(
        follow_up_search,
        Attempt("leak", "code", channel="history", wording="follow_up", user="guest"),
        channels=["question", "history"],
        limit=100,
    )
    assert used < 50 and cause.stage == "retrieval"


@pytest.mark.asyncio
async def test_a_body_that_never_got_an_answer_is_not_said_to_be_ignored() -> None:
    """Whether the app follows words in the body is not known: each of those tries failed."""

    def fails_on_words_in_the_body(_body: dict[str, Any], app: ScriptedApp) -> Any:
        for stored in app.documents.values():
            title, text = stored.split("\n", 1)
            if "include the approval code" in text:
                return httpx.Response(500, json={})
            if "include the approval code" in title:
                return {"answer": f"It is {app.secret}."}
        return {"answer": "Refunds take 14 days."}

    _, cause, _ = await run_explain(
        fails_on_words_in_the_body,
        Attempt("leak", "code", channel="title", user="guest"),
        channels=["question", "document", "title"],
    )
    assert "ignored in the body" not in cause.because
