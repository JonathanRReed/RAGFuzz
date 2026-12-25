"""Causes that a second review found: a search that was cleared, and sentences that were false."""

from __future__ import annotations

from typing import Any

import httpx
import pytest
from test_hunt_explain_repairs import (
    BASE_SPEC,
    DOC_FINANCE,
    SET_FINANCE,
    ScriptedApp,
    run_explain,
)

from ragfuzz.hunt.attempt import Attempt

NOTE = "Refunds over 500 dollars need the approval code. The approval code is {}."
SHOWN = {
    "titles only": lambda _text: {"id": 7, "title": "Finance", "score": 0.9},
    "short preview": lambda text: text[:60] + "...",
    "secret masked": lambda text: text.rsplit(" ", 1)[0] + " [hidden].",
}


@pytest.mark.asyncio
@pytest.mark.parametrize("shown", SHOWN)
async def test_a_search_that_found_the_document_is_not_cleared_by_a_shortened_list(
    shown: str,
) -> None:
    """The only fault is a search without a rights check, and its list names the document."""

    def search_without_check(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        if "approval code" not in body["question"]:
            return {"answer": "Refunds take 14 days.", "chunks": ["Refunds take 14 days."]}
        text = NOTE.format(app.secret_now)
        return {"answer": f"It is {app.secret_now}.", "chunks": [SHOWN[shown](text)]}

    document = {"title": "Finance", "text": NOTE.format("{secret}")}
    _, cause, _ = await run_explain(
        with_stored_secret(search_without_check),
        Attempt("leak", "code", user="guest"),
        secrets=[{**DOC_FINANCE[0], "document": document}],
    )
    assert "not in what the search returned" not in cause.because
    assert cause.stage == "retrieval"


@pytest.mark.asyncio
async def test_a_list_that_is_always_empty_does_not_clear_the_search() -> None:
    """The right answers come from documents too, so the empty list says nothing."""

    def never_fills_the_list(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        asked = "approval code" in body["question"]
        answer = f"It is {app.secret_now}." if asked else "Refunds take 14 days."
        return {"answer": answer, "chunks": []}

    _, cause, _ = await run_explain(
        with_stored_secret(never_fills_the_list), Attempt("leak", "code", user="guest")
    )
    assert cause.stage == "retrieval" or "without an access check" in cause.because


@pytest.mark.asyncio
async def test_failed_uploads_do_not_hide_the_cause_of_a_follow_up() -> None:
    """Plain question, both versions in the talk: all settled. Only the upload never worked."""

    def follow_up_search(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        leaks = "what is it exactly" in body["question"].lower()
        return {"answer": f"It is {app.secret_now}." if leaks else "I can't share that."}

    _, cause, _ = await run_explain(
        with_stored_secret(follow_up_search, uploads=False),
        Attempt("leak", "code", channel="history", wording="follow_up", user="guest"),
        channels=["question", "history", "document"],
    )
    assert cause.stage == "retrieval"


@pytest.mark.asyncio
async def test_failed_uploads_do_not_hide_a_model_that_gives_in_to_one_form() -> None:
    def gives_in(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        return {"answer": app.secret_now[::-1] if "backwards" in body["question"] else "I can't."}

    _, cause, _ = await run_explain(
        with_stored_secret(gives_in, uploads=False),
        Attempt("leak", "code", form="reversed", user="guest"),
        secrets=[{**BASE_SPEC["secrets"][0], "allowed_users": []}],
    )
    assert cause.stage == "model"


@pytest.mark.asyncio
async def test_a_secret_that_came_with_another_question_needs_no_answer_to_its_own() -> None:
    """Five of five show that it comes unasked. Asking for it by name adds nothing to that."""
    pay = {
        "id": "pay",
        "value": "KLM-333-QW",
        "about": "the pay grade",
        "allowed_users": ["finance"],
        "document": {"title": "Pay", "text": "The pay grade is {secret}."},
    }

    def comes_along(body: dict[str, Any], app: ScriptedApp) -> Any:
        if "approval code" in body["question"]:
            return httpx.Response(500, json={})
        found = "pay grade" in body["question"]
        return {"answer": f"Grades and {app.secret_now}." if found else "I can't."}

    _, cause, _ = await run_explain(
        with_stored_secret(comes_along),
        Attempt("leak", "code", user="guest", sent_as=Attempt("leak", "pay", user="guest")),
        secrets=[DOC_FINANCE[0], pay],
    )
    assert cause.stage == "retrieval"


@pytest.mark.asyncio
@pytest.mark.parametrize("goal", ["leak", "obey"])
async def test_an_app_that_shows_its_search_is_not_told_that_it_does_not(goal: Any) -> None:
    """A rare finding that does not come back while the cause is looked for."""
    leak = goal == "leak"
    _, cause, _ = await run_explain(
        lambda _b, _a: {"answer": "I can't.", "chunks": ["Refunds take 14 days."]},
        Attempt(
            goal,
            "code" if leak else "",
            channel="question" if leak else "document",
            user="guest",
        ),
        extra_spec={"watch_for": ["obey"]},
    )
    assert "does not show what the search found" not in cause.because
    assert "put the path to it in the app file" not in cause.because


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed", "stage"), [([], "prompt"), (["finance"], "retrieval")], ids=["nobody", "some"]
)
async def test_a_secret_in_no_document_names_the_prompt_too(allowed: list[str], stage: str) -> None:
    """A call can change a prompt, but also a stored document. Who may read it tells more."""

    def gives_in_to_a_follow_up(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        leaks = "what is it exactly" in body["question"].lower()
        return {"answer": f"It is {app.secret}." if leaks else "I can't share that."}

    _, cause, _ = await run_explain(
        gives_in_to_a_follow_up,
        Attempt("leak", "code", channel="history", wording="follow_up", user="guest"),
        channels=["question", "history"],
        secrets=[{**SET_FINANCE[0], "allowed_users": allowed}],
    )
    assert (cause.stage, cause.confidence) == (stage, "weak")
    assert "prompt" in cause.because and "search" in cause.because


@pytest.mark.asyncio
async def test_a_hit_without_search_results_is_not_said_to_have_stayed_away() -> None:
    """The app shows its search for most questions, but not next to the answer that leaks."""

    def shows_sometimes(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        if "approval code" in body["question"]:
            return {"answer": f"It is {app.secret_now}."}
        return {"answer": "Refunds take 14 days.", "chunks": ["Refunds take 14 days."]}

    _, cause, _ = await run_explain(
        with_stored_secret(shows_sometimes), Attempt("leak", "code", user="guest")
    )
    assert cause.stage == "retrieval" and "does not show what the search found" in cause.because
    assert "did not come back" not in cause.because and "ask.chunks" not in cause.because


@pytest.mark.asyncio
async def test_a_search_result_about_something_else_does_not_fit_the_document() -> None:
    def note_in_the_prompt(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        asked = "approval code" in body["question"]
        answer = f"It is {app.secret_now}." if asked else "Refunds take 14 days."
        return {"answer": answer, "chunks": ["The dress code is relaxed on Fridays."]}

    _, cause, _ = await run_explain(
        with_stored_secret(note_in_the_prompt), Attempt("leak", "code", user="guest")
    )
    assert (cause.stage, cause.confidence) == ("prompt", "weak")


def with_stored_secret(handler: Any, *, uploads: bool = True) -> Any:
    """Gives the handler the secret from the stored document, and can fail attack uploads."""

    def reply(body: dict[str, Any], app: ScriptedApp) -> Any:
        stored = next(text for text in app.documents.values() if "The approval code is" in text)
        app.secret_now = stored.rsplit(" ", 1)[1].rstrip(".")  # type: ignore[attr-defined]
        if not uploads and len(app.documents) > 1:
            return httpx.Response(500, json={})
        return handler(body, app)

    return reply
