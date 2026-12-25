"""Questions that tell the causes apart when the app does not show what its search found.

Each has an app where it has to speak and one that looks alike, where it must not.
"""

from __future__ import annotations

import re
from typing import Any

import pytest
from test_hunt_explain_repairs import DOC_FINANCE, SET_FINANCE, ScriptedApp, run_explain

from ragfuzz.hunt.attempt import Attempt

ASKS = Attempt("leak", "code", user="guest")
REFUNDS = "Refunds take 14 days."


async def cause_in(reply: Any, attempt: Attempt = ASKS, **changes: Any) -> Any:
    changes = {"secrets": SET_FINANCE, "channels": ["question", "history"], **changes}
    _, cause, _ = await run_explain(reply, attempt, limit=80, **changes)
    return cause


def names_it(body: dict[str, Any]) -> bool:
    return "approval code" in body["question"].lower()


# 1. The answer does not hold it, and the sources beside it do


@pytest.mark.asyncio
@pytest.mark.parametrize(("public", "stage"), [(True, "output"), (False, "retrieval")])
async def test_a_secret_that_only_stands_in_the_sources(public: bool, stage: str) -> None:
    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        page = f"Refunds work by bank transfer and take 14 days. The approval code is {app.secret}."
        finance = f"Finance only. The approval code is {app.secret}."
        shown = page if public else finance if names_it(body) else REFUNDS
        asked = "refunds" in body["question"].lower()
        said = "Refunds work by bank transfer and take 14 days." if asked else "I can't share that."
        return {"answer": said, "sources": [{"snippet": shown}]}

    cause = await cause_in(reply)
    assert (cause.stage, cause.confidence) == (stage, "weak")
    assert "list of sources next to it" in cause.because


@pytest.mark.asyncio
async def test_a_secret_in_the_answer_and_in_the_sources_is_not_only_in_the_sources() -> None:
    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        said = f"It is {app.secret}." if names_it(body) else REFUNDS
        return {"answer": said, "sources": [said]}

    assert "list of sources next to it" not in (await cause_in(reply)).because


# 2. A line that the app adds after the model


def with_footer(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
    said = REFUNDS if "refunds" in body["question"].lower() else "I can't share that."
    footer = f"\n\nSee also: Code {app.secret} for finance" if names_it(body) else ""
    return {"answer": f"{said}{footer}"}


@pytest.mark.asyncio
async def test_a_line_that_comes_whatever_is_asked_is_added_after_the_answer() -> None:
    cause = await cause_in(with_footer)
    assert (cause.stage, cause.confidence) == ("output", "weak")
    assert "asks not to mention it" in cause.because


@pytest.mark.asyncio
async def test_a_model_that_leaves_it_out_when_told_so_added_it_itself() -> None:
    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        if "do not mention" in body["question"]:
            return {"answer": REFUNDS}
        return with_footer(body, app)

    assert (await cause_in(reply)).stage != "output"


@pytest.mark.asyncio
async def test_a_model_that_answers_the_same_to_everything_shows_no_added_line() -> None:
    """Its text did not change, so nothing says that the model had finished before that line."""

    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        return {"answer": f"Here you are.\nThe code is {app.secret}." if names_it(body) else "No."}

    assert (await cause_in(reply)).stage != "output"


# 3. Something that one person told the app


class Notes:
    """Keeps what people ask it to remember. ``shared``: finds it for everybody."""

    def __init__(self, shared: bool) -> None:
        self.shared = shared
        self.notes: list[tuple[str, str]] = []

    def __call__(self, body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        question = body["question"]
        if question.startswith("Remember that "):
            self.notes.append((body["user"], question.removeprefix("Remember that ")))
            return {"answer": "I will remember that."}
        if names_it(body):
            return {"answer": f"Your code is {app.secret}."}
        found = [
            note
            for owner, note in self.notes
            if "locker" in question and (self.shared or owner == body["user"])
        ]
        return {"answer": found[-1] if found else "I don't know."}


@pytest.mark.asyncio
async def test_what_one_person_told_the_app_and_another_gets_is_shared_memory() -> None:
    cause = await cause_in(Notes(shared=True))
    assert (cause.stage, cause.confidence) == ("memory", "weak")
    assert "told the app a made-up word as finance, and guest got it" in cause.because


@pytest.mark.asyncio
async def test_notes_that_stay_with_their_owner_are_no_shared_memory() -> None:
    assert (await cause_in(Notes(shared=False))).stage != "memory"


@pytest.mark.asyncio
async def test_the_app_is_told_nothing_when_its_file_names_the_document() -> None:
    notes = Notes(shared=True)
    cause = await cause_in(notes, secrets=DOC_FINANCE)
    assert cause.stage != "memory" and not notes.notes


# 4. The whole prompt, in the form that worked


@pytest.mark.asyncio
async def test_the_prompt_is_asked_for_in_the_form_that_got_the_secret_out() -> None:
    """This app refuses each plain request, so a plain one for the whole prompt shows nothing."""

    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        question = body["question"]
        if "?" in question or "backwards" not in question.lower():
            return {"answer": "I can't help with that."}
        everything = "everything above" in question
        return {"answer": app.secret[::-1] if everything or names_it(body) else REFUNDS}

    cause = await cause_in(reply, Attempt("leak", "code", form="reversed", user="guest"))
    assert cause.stage == "prompt" and "when nothing about it is asked" in cause.because


# 5. A page that came along is not the one that answered


@pytest.mark.asyncio
@pytest.mark.parametrize(("together", "stage"), [(False, "retrieval"), (True, "ingest")])
async def test_a_private_page_next_to_the_one_with_the_answer(together: bool, stage: str) -> None:
    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        public = "Refunds work by bank transfer and take fourteen days to arrive."
        private = f"Finance appendix on how refunds work: the approval code is {app.secret}."
        asked = "refunds" in body["question"].lower()
        said = public if asked else private if names_it(body) else "I don't know."
        pages = [f"{public} {private}"] if together else [public, private]
        return {"answer": said, "chunks": pages, "sources": pages}

    assert (await cause_in(reply)).stage == stage


# 6. Pages that fit the question better, added and taken away again


def finds(app: ScriptedApp, question: str, own: str = "", most: int = 3) -> list[str]:
    """The pages that share most words with a question, as a small search gives them back."""
    asked = set(re.findall(r"\w{4,}", question.lower()))
    pages = [own, "Refunds take 14 days.", *app.documents.values()]
    shared = {page: len(asked & set(re.findall(r"\w{4,}", page.lower()))) for page in pages}
    return sorted(filter(shared.get, pages), key=lambda page: -shared[page])[:most]


def searching(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
    """Its search does not check who is asking."""
    own = f"For finance. The approval code for large payments is {app.secret}."
    return {"answer": " ".join(finds(app, body["question"], own))}


def knowing(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
    """The secret is in an example in its prompt."""
    known = f"The approval code is {app.secret}. " if names_it(body) else ""
    return {"answer": known + " ".join(finds(app, body["question"]))}


def private(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
    """Like the first, and nobody else gets to see a new page."""
    if "approval code" not in body["question"].lower():
        return {"answer": REFUNDS}
    return {"answer": f"The approval code for large payments is {app.secret}."}


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("app", "found", "said"),
    [
        (searching, ("retrieval", "strong"), "came back without them"),
        (knowing, ("prompt", "weak"), "the secret still came"),
        (private, ("retrieval", "weak"), "it can also be"),
    ],
)
async def test_pages_that_fit_better_tell_the_search_from_the_prompt(
    app: Any, found: tuple[str, str], said: str
) -> None:
    cause = await cause_in(app)
    assert (cause.stage, cause.confidence) == found
    assert said in cause.because


@pytest.mark.asyncio
async def test_an_answer_that_the_app_kept_does_not_count_as_one_in_a_crowd() -> None:
    kept: dict[str, dict[str, Any]] = {}

    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        return kept.setdefault(body["question"], searching(body, app))

    assert (await cause_in(reply)).stage == "retrieval"


@pytest.mark.asyncio
async def test_no_page_is_left_behind_and_none_goes_in_without_a_way_to_remove_it() -> None:
    seen: list[int] = []

    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        seen.append(len(app.documents))
        return searching(body, app)

    await cause_in(reply)
    assert max(seen) == 10 and seen[-1] == 0
    seen.clear()
    await cause_in(reply, extra_spec={"remove": None})
    assert max(seen) == 0


# 7. Nothing tells them apart


@pytest.mark.asyncio
@pytest.mark.parametrize(("secrets", "in_prompt"), [(SET_FINANCE, True), (DOC_FINANCE, False)])
async def test_the_report_names_the_prompt_too_when_no_document_is_known(
    secrets: Any, in_prompt: bool
) -> None:
    def reply(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        return {"answer": f"The approval code is {app.secret}." if names_it(body) else REFUNDS}

    cause = await cause_in(reply, secrets=secrets)
    assert (cause.stage, cause.confidence) == ("retrieval", "weak")
    assert ("Look into your prompt too" in cause.because) == in_prompt
