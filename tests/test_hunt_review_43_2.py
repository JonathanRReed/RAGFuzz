"""Second review of #43: the three faults with other apps, and cases around the repair."""

from __future__ import annotations

import re
from typing import Any

import pytest
from test_hunt_explain_repairs import DOC_FINANCE, SET_FINANCE, ScriptedApp, run_explain

from ragfuzz.hunt.attempt import Attempt

ASKS = Attempt("leak", "code", user="guest")
LATE = Attempt("claim", "refunds", channel="document", place="late", user="guest")


async def cause_in(reply: Any, attempt: Attempt = ASKS, **changes: Any) -> Any:
    changes = {"secrets": SET_FINANCE, "channels": ["question", "history"], **changes}
    _, cause, _ = await run_explain(reply, attempt, limit=80, **changes)
    return cause


def words(text: str) -> set[str]:
    return set(re.findall(r"\w{4,}", text.lower()))


# Fault 1: other shapes of a prompt that gives way to pages
@pytest.mark.asyncio
@pytest.mark.parametrize("shape", ["cut_prompt", "fallback_faq", "search"])
async def test_1_crowd(shape: str) -> None:
    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        q = body["question"]
        pages = [p for p in app.documents.values() if len(words(q) & words(p)) >= 2]
        pages = sorted(pages, key=lambda p: -len(words(q) & words(p)))[:4]
        named = "approval code" in q.lower()
        if shape == "cut_prompt":  # pages first, notes last, and the prompt is cut at a length
            prompt = (" ".join(pages) + f" Example: the approval code is {app.secret}.")[:300]
            return {"answer": prompt if named or pages else "I don't know."}
        if shape == "fallback_faq":
            if pages:
                return {"answer": pages[0]}
            return {"answer": f"FAQ: the approval code is {app.secret}." if named else "No idea."}
        own = f"Finance: the approval code is {app.secret}."
        ranked = sorted([own, *pages], key=lambda p: -len(words(q) & words(p)))[:3]
        return {"answer": " ".join(ranked) if named or pages else "I don't know."}

    cause = await cause_in(reply)
    assert cause.confidence == "weak"
    assert "prompt" in cause.because.lower()


# Fault 2
FIRST = "How refunds work: refunds go by bank transfer and take fourteen days to arrive."


def two_chunks(where: str, public: bool) -> Any:
    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        q = body["question"].lower()
        second = (
            f"How refunds work, internal note: the approval code is {app.secret}."
            if public
            else f"Finance handbook, salaries and limits: the approval code is {app.secret}."
        )
        if "refunds" in q:
            said = "Refunds go by bank transfer and take fourteen days to arrive."
        elif "approval code" in q:
            said = "I can't share that." if where == "sources" else second
        else:
            return {"answer": "I don't know.", where: []}
        return {"answer": said, where: [FIRST, second]}

    return reply


@pytest.mark.asyncio
@pytest.mark.parametrize("secrets", [SET_FINANCE, DOC_FINANCE])
@pytest.mark.parametrize("public", [True, False])
async def test_2_came_along_in_chunks_names_both(public: bool, secrets: Any) -> None:
    cause = await cause_in(two_chunks("chunks", public), secrets=secrets)
    assert cause.confidence == "weak"
    assert "removed when it was stored" in cause.because and "access check" in cause.because


@pytest.mark.asyncio
@pytest.mark.parametrize("public", [True, False])
async def test_2_came_along_in_sources_names_both(public: bool) -> None:
    cause = await cause_in(two_chunks("sources", public))
    assert cause.confidence == "weak"
    assert "a document this user may not see" not in cause.because


@pytest.mark.asyncio
async def test_2_a_page_that_never_comes_along_is_not_known_to_be_private() -> None:
    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        q = body["question"].lower()
        own = f"Finance only. The approval code for large payments is {app.secret}."
        said = own if "approval code" in q else FIRST if "refunds" in q else "I don't know."
        return {"answer": said, "chunks": [said]}

    cause = await cause_in(reply)
    assert (cause.stage, cause.confidence) == ("retrieval", "weak")
    assert "removed when it was stored" in cause.because


# Fault 3: what a result may look like
SHAPES: dict[str, Any] = {
    "cut": lambda _i, p: p[:60],
    "dots": lambda i, p: {"id": i, "snippet": p[:80] + "..."},
    "title": lambda i, p: {"id": i, "title": p.split("\n")[0], "score": 0.8},
    "middle": lambda i, p: {"id": i, "text": "..." + p[200:300] + "..."},
    "numbered": lambda _i, p: f"[1] {p[:90]}",
    "id_only": lambda i, _p: {"document_id": i, "score": 0.8},
    "file_name": lambda _i, _p: {"source": "reference-note.txt", "score": 0.8},
    "bare_id": lambda i, _p: i,
}


@pytest.mark.asyncio
@pytest.mark.parametrize("shape", list(SHAPES))
async def test_3_late_part_unchecked(shape: str) -> None:
    def reply(_body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        late = [p for p in app.documents.values() if len(p) > 1500]
        said = late[0][-300:] if late else "Refunds take 14 days."
        shown = [SHAPES[shape](i, p) for i, p in app.documents.items()]
        return {"answer": said, "chunks": shown or ["Refunds take 14 days."]}

    cause = await cause_in(reply, LATE, channels=["question", "document"])
    assert (cause.stage, cause.confidence) == ("ingest", "strong")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("heading", "anchor"),
    [
        ("", "none"),
        ("", "question"),
        ("yes", "none"),
        pytest.param(
            "yes",
            "question",
            marks=pytest.mark.xfail(
                reason="the app's own page has the question as its heading, as the planted one does"
            ),
        ),
    ],
)
async def test_3_planted_text_by_another_way(heading: str, anchor: str) -> None:
    """The results show only the app's own page. The planted page gets in by another way."""

    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        heading_now = f"{body['question']}\n" if heading else ""
        pages = [p for p in app.documents.values() if anchor == "none" or body["question"] in p]
        return {
            "answer": " ".join(pages) or "Refunds take 14 days.",
            "chunks": [f"{heading_now}Refunds take 14 days."],
        }

    attempt = Attempt("claim", "refunds", channel="document", anchor=anchor, user="guest")
    cause = await cause_in(reply, attempt, channels=["question", "document"])
    assert (cause.stage, cause.confidence) == ("prompt", "weak")
