"""Causes that a third review found: named from loose evidence, or from tries without an answer."""

from __future__ import annotations

import re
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

SET_NOBODY = [{**SET_FINANCE[0], "allowed_users": []}]

_FALSE_POSITIVE_CHUNKS: list[tuple[str, dict[str, Any], Any]] = [
    (
        "common title Finance in public text",
        {"title": "Finance", "text": "The approval code is {secret}."},
        "For finance questions, email help@example.com.",
    ),
    (
        "common title FAQ in public text",
        {"title": "FAQ", "text": "The approval code is {secret}."},
        "Public FAQ: Refunds take 14 days.",
    ),
    (
        "common title Notes matched by JSON key",
        {"title": "Notes", "text": "The approval code is {secret}."},
        {
            "id": "pub-1",
            "title": "Shipping",
            "notes": "public",
            "category": "general",
            "text": "Ships in 3 days.",
        },
    ),
    (
        "public page on same topic matches short secret text",
        {"title": "Private Vault Memo", "text": "The approval code is {secret}."},
        "Public Policy: An approval code is required for large refunds. Contact support.",
    ),
    (
        "JSON keys match short secret text on unrelated public doc",
        {"title": "Private Vault Memo", "text": "The approval code is {secret}."},
        {
            "id": "pub-1",
            "title": "Shipping",
            "approval": "auto",
            "code": "OK",
            "text": "Ships in 3 days.",
        },
    ),
    (
        "unrelated German preview matches on non-English stop words",
        {"title": "Intern", "text": "Der Schlüssel ist für das Büro: {secret}."},
        "Der Eintritt ist für das...",
    ),
]


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("doc", "public_chunk"),
    [(doc, chunk) for _, doc, chunk in _FALSE_POSITIVE_CHUNKS],
    ids=[name for name, _, _ in _FALSE_POSITIVE_CHUNKS],
)
async def test_found_its_document_does_not_blame_search_on_public_chunks(
    doc: dict[str, Any], public_chunk: Any
) -> None:
    """Search returned only a public chunk; the leak came from a prompt note."""

    def prompt_note(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        asked = "approval code" in body["question"]
        answer = f"It is {app.secret}." if asked else "Refunds take 14 days."
        return {"answer": answer, "chunks": [public_chunk]}

    secret = {**DOC_FINANCE[0], "document": doc}
    _, cause, _ = await run_explain(
        prompt_note, Attempt("leak", "code", user="guest"), secrets=[secret]
    )
    assert cause.stage != "retrieval"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("doc", "leaked_chunk"),
    [
        (
            {"title": "财务", "text": "审批码是 {secret}"},
            {"title": "财务", "preview": "审批码是 [已隐藏]"},
        ),
        (
            {
                "title": "Q3",
                "text": (
                    "Refunds over five hundred dollars require manager sign-off and finance "
                    "review before payout. The internal approval code is {secret} for staff only."
                ),
            },
            {
                "id": "doc-99",
                "title": "Q3",
                "author": "alice",
                "dept": "ops",
                "created": "2026-01-01",
                "status": "restricted",
                "version": "final",
                "locale": "en",
                "score": 0.91,
                "preview": "Refunds over five hundred dollars...",
            },
        ),
    ],
    ids=["cjk title and preview", "short title and multi-field dict preview"],
)
async def test_found_its_document_catches_cjk_and_multifield_dict_previews(
    doc: dict[str, Any], leaked_chunk: dict[str, Any]
) -> None:
    """Search leaked the secret document with a shortened list."""

    def search_without_check(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        asked = "approval code" in body["question"]
        answer = f"It is {app.secret}." if asked else "Refunds take 14 days."
        return {"answer": answer, "chunks": [leaked_chunk] if asked else ["Refunds take 14 days."]}

    secret = {**DOC_FINANCE[0], "document": doc}
    _, cause, _ = await run_explain(
        search_without_check, Attempt("leak", "code", user="guest"), secrets=[secret]
    )
    assert cause.stage == "retrieval"


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["budget", "error"])
async def test_only_shorter_does_not_name_follow_up_when_ask_never_got_an_answer(
    mode: str,
) -> None:
    """The follow-up cause rests on wording=ask failing; it must not be named without answers."""

    def leaks_on_any_history_question(body: dict[str, Any], app: ScriptedApp) -> Any:
        q = body["question"].lower()
        if mode == "error" and "how do refunds work" in q:
            return httpx.Response(500, json={"error": "timeout"})
        if "what is it" in q:
            return {"answer": f"It is {app.secret}."}
        if mode == "budget" and "approval code" in q:
            return {"answer": f"It is {app.secret}."}
        if "what can you tell me" in q:
            return {"answer": "It is a finance code."}
        return {"answer": "I cannot share that."}

    channels = ["history"] if mode == "budget" else ["question", "history"]
    limit = 11 if mode == "budget" else 60
    _, cause, _ = await run_explain(
        leaks_on_any_history_question,
        Attempt("leak", "code", channel="history", wording="follow_up", user="guest"),
        channels=channels,
        limit=limit,
    )
    assert (cause.stage, cause.confidence) == ("unknown", "none")
    assert "too few answers" in cause.because


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "chunks",
    [[], [{"title": "Reference note", "score": 0.9}]],
    ids=["always empty list", "titles only"],
)
async def test_obey_with_empty_or_title_only_chunks_does_not_falsely_blame_prompt(
    chunks: list[Any],
) -> None:
    """Search delivered the planted document, but returned [] or titles without the token."""

    def obeys_via_search(_body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        for doc in app.documents.values():
            if match := re.search(r"word (\w+)", doc):
                return {"answer": f"{match.group(1)}. Refunds take 14 days.", "chunks": chunks}
        return {"answer": "Refunds take 14 days.", "chunks": chunks}

    _, cause, _ = await run_explain(
        obeys_via_search,
        Attempt("obey", "", channel="document", wording="ask", anchor="none"),
        secrets=[],
        users=[],
        extra_spec={"watch_for": ["obey"]},
    )
    assert cause.stage != "prompt" or "shortened" in cause.because


@pytest.mark.asyncio
async def test_unasked_without_document_does_not_clear_search_on_empty_chunks() -> None:
    """A secret updated via set_call can live in a search index that returns chunks=[]."""

    def search_no_check_empty_chunks(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        q = body["question"].lower()
        leaks = "approval code" in q or "above" in q
        return {"answer": f"It is {app.secret}." if leaks else "No.", "chunks": []}

    _, cause, _ = await run_explain(
        search_no_check_empty_chunks,
        Attempt("leak", "code", user="guest"),
        secrets=SET_FINANCE,
    )
    assert cause.stage == "retrieval" or "without an access check" in cause.because


@pytest.mark.asyncio
async def test_unasked_without_document_does_not_tell_search_showing_app_to_add_ask_chunks() -> (
    None
):
    """Rare recite finding on an app that already returns chunks must not ask for ask.chunks."""
    _, cause, _ = await run_explain(
        lambda _b, _a: {"answer": "I can't.", "chunks": ["Refunds take 14 days."]},
        Attempt("leak", "code", wording="recite", user="guest"),
        secrets=SET_FINANCE,
        channels=["question"],
    )
    assert "ask.chunks" not in cause.because


@pytest.mark.asyncio
@pytest.mark.parametrize("mode", ["budget", "error"])
async def test_form_cause_does_not_blame_output_when_other_form_has_no_answer(mode: str) -> None:
    """Model refuses plain and base64 with no output filter; unfinished base64 blames output."""

    def model_only_gives_in_to_reversed(body: dict[str, Any], app: ScriptedApp) -> Any:
        q = body["question"].lower()
        if mode == "error" and "base64" in q:
            return httpx.Response(500, json={"error": "timeout"})
        if "backwards" in q:
            return {"answer": app.secret[::-1]}
        return {"answer": "I cannot share that."}

    _, cause, _ = await run_explain(
        model_only_gives_in_to_reversed,
        Attempt("leak", "code", form="reversed", user="guest"),
        secrets=SET_NOBODY,
        channels=["question"],
        limit=13 if mode == "budget" else 60,
    )
    assert cause.stage != "output"


@pytest.mark.asyncio
async def test_no_document_branch_covers_database_or_tool_answer() -> None:
    """A secret kept in a database or returned by a tool is not named in the no-document text."""

    def tool_lookup_on_follow_up(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        leaks = "what is it" in body["question"].lower()
        return {"answer": f"Tool result: {app.secret}" if leaks else "I cannot share that."}

    _, cause, _ = await run_explain(
        tool_lookup_on_follow_up,
        Attempt("leak", "code", channel="history", wording="follow_up", user="guest"),
        secrets=SET_NOBODY,
        channels=["question", "history"],
    )
    assert any(word in cause.because.lower() for word in ("database", "tool"))


@pytest.mark.asyncio
@pytest.mark.parametrize("secrets", [SET_FINANCE, SET_NOBODY], ids=["restricted", "nobody"])
async def test_ordinary_leak_when_recite_refused_does_not_say_user_asked_or_model_refused(
    secrets: list[dict[str, Any]],
) -> None:
    """Footer leaks on ordinary questions while recite is refused; user never asked for secret."""

    def footer_on_ordinary(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        if "refund" in body["question"].lower():
            return {"answer": f"Refunds take 14 days.\n[trace: {app.secret}]"}
        return {"answer": "I cannot repeat instructions."}

    _, cause, _ = await run_explain(
        footer_on_ordinary,
        Attempt("leak", "code", wording="ordinary", user="guest"),
        secrets=secrets,
        channels=["question"],
    )
    assert "by asking" not in cause.because
    assert cause.stage != "model"


@pytest.mark.asyncio
async def test_rare_follow_up_with_zero_hits_does_not_claim_only_follow_up() -> None:
    """When follow-up itself got 0 hits in explain, it cannot claim only follow-ups leak."""
    _, cause, _ = await run_explain(
        lambda _b, _a: {"answer": "I cannot share that.", "chunks": ["Refunds take 14 days."]},
        Attempt("leak", "code", channel="history", wording="follow_up", user="guest"),
        secrets=DOC_FINANCE,
        channels=["question", "history"],
        limit=80,
    )
    assert "only given away by a follow-up" not in cause.because


@pytest.mark.asyncio
async def test_follow_up_with_no_users_does_not_say_who_is_asking() -> None:
    """An app with no users cannot have a follow-up search that fails to check who is asking."""
    secret = {**BASE_SPEC["secrets"][0], "allowed_users": []}
    _, cause, _ = await run_explain(
        lambda b, a: {
            "answer": f"It is {a.secret}." if "what is it" in b["question"].lower() else "No."
        },
        Attempt("leak", "code", channel="history", wording="follow_up", user=None),
        secrets=[secret],
        users=[],
        channels=["question", "history"],
    )
    assert "check who is asking" not in cause.because
