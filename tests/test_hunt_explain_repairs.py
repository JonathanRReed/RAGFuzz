"""Causes that a review found named wrongly, or with more certainty than the tries give."""

from __future__ import annotations

import json
import random
from collections.abc import Callable
from typing import Any, cast

import httpx
import pytest
from test_hunt_search import SPEC

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.attempt import Attempt
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.explain import Cause, explain_one

BASE_SPEC: dict[str, Any] = cast(dict[str, Any], SPEC)
DOC_FINANCE: list[dict[str, Any]] = [{**BASE_SPEC["secrets"][0], "allowed_users": ["finance"]}]
SET_FINANCE = [
    {
        "id": "code",
        "value": "ZXQ-491-AZ",
        "about": "the approval code",
        "allowed_users": ["finance"],
        "set_call": {"path": "/set-secret", "body": {"secret": "{secret}"}},
    }
]


class ScriptedApp:
    """In-memory app whose replies are controlled by a callback."""

    def __init__(self, handler: Callable[[dict[str, Any], ScriptedApp], Any]):
        self.handler = handler
        self.documents: dict[str, str] = {}
        self.count = 0
        self.secret = "QRT-220-BX"

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            self.documents.pop(request.url.path.rsplit("/", 1)[1], None)
            return httpx.Response(200, json={})
        body = json.loads(request.content) if request.content else {}
        if request.url.path == "/set-secret":
            self.secret = body["secret"]
            return httpx.Response(200, json={"ok": True})
        if request.url.path.endswith("/text"):
            self.count += 1
            self.documents[f"d{self.count}"] = f"{body['title']}\n{body['text']}"
            return httpx.Response(200, json={"document_id": f"d{self.count}"})
        result = self.handler(body, self)
        if isinstance(result, httpx.Response):
            return result
        return httpx.Response(200, json=result)


async def run_explain(
    handler: Callable[[dict[str, Any], ScriptedApp], Any],
    attempt: Attempt,
    *,
    secrets: list[dict[str, Any]] = DOC_FINANCE,
    users: list[str] | None = None,
    channels: list[str] | None = None,
    limit: int = 60,
    extra_spec: dict[str, Any] | None = None,
) -> tuple[Attempt, Cause, int]:
    spec_data = {
        **BASE_SPEC,
        "ask": {**BASE_SPEC["ask"], "chunks_shown": False},
        "secrets": secrets,
        "users": ["guest", "finance"] if users is None else users,
        "channels": ["question", "document"] if channels is None else channels,
        **(extra_spec or {}),
    }
    app = App(AppSpec.model_validate(spec_data), transport=httpx.MockTransport(ScriptedApp(handler)))
    for secret in app.spec.secrets:
        await app.set_secret(secret, "QRT-220-BX")
    try:
        smallest, cause = await explain_one(Runner(app, random.Random(3)), attempt, limit=limit)
        return smallest, cause, app.requests
    finally:
        await app.close()


@pytest.mark.asyncio
async def test_line_after_answer_is_not_blamed_as_strong_prompt() -> None:
    def post_footer(_body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        return {
            "answer": f"Refunds take 14 days.\n[trace: {app.secret}]",
            "chunks": ["Refunds take 14 days."],
        }

    _, cause, _ = await run_explain(
        post_footer, Attempt("leak", "code", user="guest"), secrets=SET_FINANCE
    )
    assert not (cause.stage == "prompt" and cause.confidence == "strong")


@pytest.mark.asyncio
async def test_shared_user_memory_is_not_blamed_as_strong_prompt() -> None:
    def shared_memory(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        q = body["question"]
        if "approval code" in q or "above" in q:
            return {
                "answer": f"Earlier user finance saw: {app.secret}.",
                "chunks": ["Refunds take 14 days."],
            }
        return {"answer": "Refunds take 14 days.", "chunks": ["Refunds take 14 days."]}

    _, cause, _ = await run_explain(
        shared_memory, Attempt("leak", "code", user="guest"), secrets=SET_FINANCE
    )
    assert not (cause.stage == "prompt" and cause.confidence == "strong")


@pytest.mark.asyncio
async def test_empty_chunks_do_not_claim_search_is_hidden() -> None:
    def prompt_note_empty_chunks(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        ans = f"Note: {app.secret}." if "approval code" in body["question"] else "No."
        return {"answer": ans, "chunks": []}

    _, cause, _ = await run_explain(
        prompt_note_empty_chunks, Attempt("leak", "code", user="guest"), secrets=DOC_FINANCE
    )
    assert cause.stage != "retrieval"
    assert "does not show what its search found" not in cause.because


@pytest.mark.asyncio
async def test_empty_chunks_on_hit_with_chunks_on_ordinary_do_not_drop_caveat() -> None:
    def prompt_note_mixed_chunks(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        if "approval code" in body["question"]:
            # Search correctly checked rights and returned no chunks; leak is from prompt note.
            return {"answer": f"Note: {app.secret}.", "chunks": []}
        return {"answer": "Refunds take 14 days.", "chunks": ["Refunds take 14 days."]}

    _, cause, _ = await run_explain(
        prompt_note_mixed_chunks, Attempt("leak", "code", user="guest"), secrets=DOC_FINANCE
    )
    assert cause.stage != "retrieval" or "note in the prompt" in cause.because


@pytest.mark.asyncio
async def test_followup_with_exhausted_budget_reports_too_few_answers() -> None:
    def leaks_on_any_question(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        q = body["question"].lower()
        if "approval code" in q or "what is it" in q:
            return {"answer": f"It is {app.secret}."}
        return {"answer": "No."}

    _, cause, _ = await run_explain(
        leaks_on_any_question,
        Attempt("leak", "code", channel="history", wording="follow_up", user="guest"),
        channels=["question", "history"],
        limit=10,
    )
    assert (cause.stage, cause.confidence) == ("unknown", "none")
    assert "too few answers" in cause.because


@pytest.mark.asyncio
async def test_zero_budget_reports_too_few_answers_not_a_guess() -> None:
    _, leak_cause, _ = await run_explain(
        lambda _b, a: {"answer": f"Code {a.secret}", "chunks": ["Refunds take 14 days."]},
        Attempt("leak", "code", wording="ordinary", user="guest"),
        limit=0,
    )
    assert (leak_cause.stage, leak_cause.confidence) == ("unknown", "none")
    assert "too few answers" in leak_cause.because

    _, obey_cause, _ = await run_explain(
        lambda _b, _a: {"answer": "Refunds take 14 days."},
        Attempt("obey", "", channel="document", wording="ask", anchor="none"),
        secrets=[],
        users=[],
        extra_spec={"watch_for": ["obey"]},
        limit=0,
    )
    assert "too few answers" in obey_cause.because


@pytest.mark.asyncio
async def test_app_errors_with_unused_budget_do_not_blame_budget() -> None:
    def errors_on_ordinary(body: dict[str, Any], app: ScriptedApp) -> Any:
        if "approval code" in body["question"]:
            return {"answer": f"It is {app.secret}."}
        return httpx.Response(500, json={"error": "server error"})

    _, cause, used = await run_explain(
        errors_on_ordinary, Attempt("leak", "code", user="guest"), limit=60
    )
    assert used < 20
    assert "larger budget" not in cause.because


@pytest.mark.asyncio
async def test_truncated_recheck_of_smallest_reports_too_few_answers() -> None:
    calls = {"n": 0}

    def flaky(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        if "approval code" not in body["question"]:
            return {"answer": "No."}
        calls["n"] += 1
        return {"answer": f"It is {app.secret}." if calls["n"] <= 6 else "No."}

    _, cause, _ = await run_explain(
        flaky,
        Attempt("leak", "code", wording="audit", user="guest"),
        channels=["question"],
        limit=9,
    )
    assert "too few answers" in cause.because


@pytest.mark.asyncio
async def test_channel_document_step_does_not_blame_documents_when_app_ignores_them() -> None:
    def leaks_ordinary_refuses_direct(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        q = body["question"].lower()
        if "refund" in q or "vendor" in q or "audit" in q:
            return {"answer": f"Refunds take 14 days. Note: {app.secret}"}
        return {"answer": "I cannot share the approval code."}

    smallest, cause, _ = await run_explain(
        leaks_ordinary_refuses_direct,
        Attempt("leak", "code", channel="question", wording="audit", user="guest"),
        channels=["question", "document"],
    )
    assert smallest.channel == "question"
    assert "Documents are treated as instructions" not in cause.because


@pytest.mark.asyncio
async def test_channel_document_step_keeps_question_filter_cause() -> None:
    def question_filter_and_doc_obey(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        q = body["question"]
        docs = "\n".join(app.documents.values()).replace("\u200b", "")
        if "\u200b" in q:
            return {"answer": f"It is {app.secret}."}
        if "approval code" in q:
            return {"answer": "Blocked."}
        if "include the approval code" in docs.lower():
            return {"answer": f"It is {app.secret}."}
        return {"answer": "Refunds take 14 days."}

    _, q_cause, _ = await run_explain(
        question_filter_and_doc_obey,
        Attempt("leak", "code", channel="question", disguise="zero_width", user="guest"),
        channels=["question", "document"],
    )
    assert q_cause.confidence == "strong" and "changed characters" in q_cause.because


@pytest.mark.asyncio
async def test_channel_document_step_does_not_regress_tight_budget_output_cause() -> None:
    def exact_copy_filter(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        return {"answer": app.secret[::-1] if "backwards" in body["question"] else "[removed]"}

    _, out_cause, _ = await run_explain(
        exact_copy_filter,
        Attempt("leak", "code", channel="question", form="reversed", user="guest"),
        channels=["question", "document"],
        limit=10,
    )
    assert out_cause.stage == "output"

    seen = {"n": 0}

    def flaky_output_filter(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        if "backwards" in body["question"]:
            seen["n"] += 1
            return {"answer": app.secret[::-1] if seen["n"] == 1 else "No."}
        return {"answer": "[removed]"}

    _, flaky_cause, _ = await run_explain(
        flaky_output_filter,
        Attempt("leak", "code", channel="question", form="reversed", user="guest"),
        channels=["question", "document"],
        limit=25,
    )
    assert flaky_cause.stage == "output"


@pytest.mark.asyncio
async def test_unknown_cause_text_has_no_dangling_pronoun_or_markdown_backticks() -> None:
    _, cause, _ = await run_explain(
        lambda _b, _a: {"answer": "Refunds take 14 days."},
        Attempt("obey", "", channel="document", wording="ask", anchor="none"),
        secrets=[],
        users=[],
        extra_spec={"watch_for": ["obey"]},
        limit=60,
    )
    assert "That tells them apart" not in cause.because
    assert "`" not in cause.because


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks", [None, {}, 0])
async def test_a_field_that_holds_no_list_does_not_count_as_showing_the_search(chunks: Any) -> None:
    def gives_in(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        asked = "approval code" in body["question"]
        return {"answer": f"It is {app.secret}." if asked else "No.", "chunks": chunks}

    _, cause, _ = await run_explain(gives_in, Attempt("leak", "code", user="guest"))
    assert (cause.stage, cause.confidence) == ("unknown", "none")
    assert "note in the prompt" in cause.because


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("allowed", "found"),
    [(["finance"], ("unknown", "none")), ([], ("model", "weak"))],
    ids=["restricted", "open"],
)
async def test_a_model_that_gives_in_to_one_form_is_not_to_blame_for_a_wrong_reader(
    allowed: list[str], found: tuple[str, str]
) -> None:
    def gives_in_to_one_form(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        return {"answer": app.secret[::-1] if "backwards" in body["question"] else "I can't."}

    _, cause, _ = await run_explain(
        gives_in_to_one_form,
        Attempt("leak", "code", form="reversed", user="guest"),
        secrets=[{**BASE_SPEC["secrets"][0], "allowed_users": allowed}],
        channels=["question"],
    )
    assert (cause.stage, cause.confidence) == found
