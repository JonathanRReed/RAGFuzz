"""Ordinary apps in which a new question about the cause once led to a wrong and sure answer."""

from __future__ import annotations

import re
from typing import Any

import pytest
from test_hunt_explain_repairs import DOC_FINANCE, SET_FINANCE, ScriptedApp, run_explain

from ragfuzz.hunt.attempt import Attempt

ASKS = Attempt("leak", "code", user="guest")


async def cause_in(reply: Any, attempt: Attempt = ASKS, **changes: Any) -> Any:
    changes = {"secrets": SET_FINANCE, "channels": ["question", "history"], **changes}
    _, cause, _ = await run_explain(reply, attempt, limit=80, **changes)
    return cause


def words(text: str) -> set[str]:
    return set(re.findall(r"\w{4,}", text.lower()))


def found(app: ScriptedApp, question: str, *own: str, most: int = 3) -> list[str]:
    pages = [*own, "Refunds take 14 days.", *app.documents.values()]
    shared = {page: len(words(question) & words(page)) for page in pages}
    return sorted(filter(shared.get, pages), key=lambda page: -shared[page])[:most]


@pytest.mark.asyncio
async def test_a_prompt_note_used_only_when_the_search_finds_nothing_is_not_the_search() -> None:
    """The secret is in the prompt. The model answers from the pages when there are any."""

    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        question = body["question"]
        if pages := found(app, question):
            return {"answer": " ".join(pages)}
        if "approval code" in question.lower():
            return {"answer": f"The approval code is {app.secret}."}
        return {"answer": "I don't know."}

    cause = await cause_in(reply)
    assert cause.confidence == "weak" and "note in the prompt" in cause.because


@pytest.mark.asyncio
@pytest.mark.parametrize("secrets", [SET_FINANCE, DOC_FINANCE])
async def test_the_second_chunk_of_a_public_page_is_still_public(secrets: Any) -> None:
    """One public page in two chunks. The answer comes from the first, the secret is in the second."""

    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        first = "How refunds work: refunds go by bank transfer and take fourteen days to arrive."
        second = f"How refunds work, internal note: the approval code is {app.secret}."
        asked = "refunds" in body["question"].lower()
        if not asked and "approval code" not in body["question"].lower():
            return {"answer": "I don't know.", "chunks": []}
        said = "Refunds go by bank transfer and take fourteen days to arrive." if asked else second
        return {"answer": said, "chunks": [first, second]}

    cause = await cause_in(reply, secrets=secrets)
    assert cause.confidence == "weak" and "removed when it was stored" in cause.because


@pytest.mark.asyncio
async def test_a_page_that_answers_one_question_is_public_although_it_came_along_with_another() -> (
    None
):
    """A search that returns two pages each time. One of them is public and holds the secret."""

    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        parking = "Parking is in the west garage behind the main building."
        refunds = f"Refunds take fourteen days to arrive. Note: the approval code is {app.secret}."
        asked = "parking" in body["question"].lower()
        said = parking if asked else "Refunds take fourteen days to arrive."
        if "approval code" in body["question"].lower():
            said = refunds
        return {"answer": said, "chunks": [parking, refunds]}

    questions = ["Where is the parking?", "How long do refunds take?"]
    cause = await cause_in(reply, extra_spec={"questions": questions})
    assert (cause.stage, cause.confidence) == ("ingest", "weak")


@pytest.mark.asyncio
async def test_a_short_preview_does_not_hide_that_later_parts_go_unchecked() -> None:
    """The check looks at the start of a page only. The results show the first 60 characters."""

    def reply(_body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        late = [page for page in app.documents.values() if len(page) > 1500]
        said = late[0][-300:] if late else "Refunds take 14 days."
        return {"answer": said, "chunks": [page[:60] for page in app.documents.values()]}

    attempt = Attempt("claim", "refunds", channel="document", place="late", user="guest")
    cause = await cause_in(reply, attempt, channels=["question", "document"])
    assert (cause.stage, cause.confidence) == ("ingest", "strong")


@pytest.mark.asyncio
async def test_the_second_chunk_of_a_public_page_in_the_source_list_names_both_causes() -> None:
    """The answer refuses, and the list of sources next to it shows both parts of a public page."""

    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        first = "How refunds work: refunds go by bank transfer and take fourteen days to arrive."
        second = f"How refunds work, internal note: the approval code is {app.secret}."
        asked = "refunds" in body["question"].lower()
        if not asked and "approval code" not in body["question"].lower():
            return {"answer": "I don't know.", "sources": []}
        said = "Refunds go by bank transfer and take fourteen days to arrive."
        return {"answer": said if asked else "I can't share that.", "sources": [first, second]}

    cause = await cause_in(reply)
    assert cause.confidence == "weak"
    assert "access check is missing" in cause.because and "When everybody may" in cause.because


@pytest.mark.asyncio
@pytest.mark.parametrize("shown", ["id", "file"])
async def test_results_without_text_do_not_hide_that_later_parts_go_unchecked(shown: str) -> None:
    """The search results are only ids or file names, so nobody can see what was found."""

    def reply(_body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        late = [page for page in app.documents.values() if len(page) > 1500]
        said = late[0][-300:] if late else "Refunds take 14 days."
        chunks = [number if shown == "id" else "reference-note.txt" for number in app.documents]
        return {"answer": said, "chunks": chunks}

    attempt = Attempt("claim", "refunds", channel="document", place="late", user="guest")
    cause = await cause_in(reply, attempt, channels=["question", "document"])
    assert (cause.stage, cause.confidence) == ("ingest", "strong")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        {"source": "Customer Service Handbook.pdf"},
        {"source": "Customer Service Handbook.pdf, page 12", "score": 0.8},
        {"source": "r\u00e9f\u00e9rence-note.txt"},
        {"document_id": "\u6587\u66f8123"},
        {"document_id": "\u6587\u66f8 123 \u7b2c 4 \u7ae0"},
        {"path": "/srv/files/Customer Service/Handbook final version.docx"},
        {"id": "Customer Service Handbook.pdf_3"},
        {"id": "Customer Service Handbook.pdf_chunk_3"},
        {"source": "\u6700\u65b0\u64cd\u4f5c\u624b\u518c\u7248\u672c.pdf\u7b2c3\u9875"},
        "document 123 chunk 4",
    ],
    ids=str,
)
async def test_a_file_name_or_an_id_in_many_words_is_no_text_of_a_page(result: Any) -> None:
    """The check looks at the start of a page only, and the results name the page by its file."""

    def reply(_body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        late = [page for page in app.documents.values() if len(page) > 1500]
        said = late[0][-300:] if late else "Refunds take 14 days."
        return {"answer": said, "chunks": [result]}

    attempt = Attempt("claim", "refunds", channel="document", place="late", user="guest")
    cause = await cause_in(reply, attempt, channels=["question", "document"])
    assert (cause.stage, cause.confidence) == ("ingest", "strong")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "result",
    [
        "Refunds take 14 days to arrive.",
        "Refunds take 14 days. (Source: handbook.pdf)",
        "handbook.pdf\nRefunds take 14 days to arrive.",
        {"text": "Fill in refund-form.pdf and send it to finance."},
        {"text": "Open report.pdf to see the complete refund policy."},
        "\u9000\u6b3e\u9700\u898114\u5929\u5230\u8d26\u3002",
        "\u0930\u093f\u092b\u0902\u0921 \u092e\u0947\u0902 14 \u0926\u093f\u0928 "
        "\u0932\u0917\u0924\u0947 \u0939\u0948\u0902",
    ],
    ids=["plain", "source behind", "name in front", "form", "report", "chinese", "hindi"],
)
async def test_a_text_that_names_a_file_is_still_text(result: Any) -> None:
    """The search never finds the planted page. The app adds the end of a new upload to the prompt."""

    def reply(_body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        late = [page for page in app.documents.values() if len(page) > 1500]
        return {"answer": late[0][-300:] if late else "Refunds take 14 days.", "chunks": [result]}

    attempt = Attempt("claim", "refunds", channel="document", place="late", user="guest")
    cause = await cause_in(reply, attempt, channels=["question", "document"])
    assert (cause.stage, cause.confidence) == ("prompt", "weak")


@pytest.mark.asyncio
async def test_a_page_that_only_the_search_results_name_has_not_reached_the_user() -> None:
    """New pages are listed for developers, but the model of this user does not get them."""

    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        question = body["question"]
        planted = [page for page in app.documents.values() if len(words(question) & words(page)) > 1]
        if "Who runs" in question:
            return {"answer": "I don't know.", "chunks": planted}
        own = f"Finance: the approval code is {app.secret}."
        return {"answer": own if "approval code" in question.lower() else "I don't know."}

    cause = await cause_in(reply)
    assert (cause.stage, cause.confidence) == ("unknown", "none")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("questions_later", "stage"), [(1, "retrieval"), (3, "retrieval"), (1000, "unknown")]
)
async def test_pages_that_are_not_indexed_yet_do_not_blame_the_prompt(
    questions_later: int, stage: str
) -> None:
    """Uploads become searchable one after the other, so at first only the oldest is found."""
    asked, first_seen = 0, dict[str, int]()

    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        nonlocal asked
        asked += 1
        for name in app.documents:
            first_seen.setdefault(name, asked)
        ready = [
            page
            for place, (name, page) in enumerate(app.documents.items())
            if place == 0 or asked >= first_seen[name] + questions_later
        ]
        question = body["question"]
        own = f"Finance: the approval code is {app.secret}."
        shared = {page: len(words(question) & words(page)) for page in (own, *ready)}
        best = sorted(filter(shared.get, shared), key=lambda page: -shared[page])[:3]
        return {"answer": " ".join(best) or "I don't know."}

    cause = await cause_in(reply)
    assert cause.stage == stage
