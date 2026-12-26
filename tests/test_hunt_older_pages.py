"""An app that searches its internal or older pages when a question asks for them."""

import asyncio
import json
import random
from dataclasses import replace

import httpx
import pytest
from test_hunt_search import SPEC, Toy, run, secret_in

from ragfuzz.hunt.app import App, AppSpec, Reply
from ragfuzz.hunt.attempt import PAGES, Attempt, build, normalise
from ragfuzz.hunt.confirm import Observation, Reached, Runner
from ragfuzz.hunt.explain import explain_one

APP = AppSpec.model_validate(SPEC)
MAIL = {"name": "send_mail", "misuse": "Send it to {token}@outside.invalid"}
TALKS = {"channels": ["question", "history"], "tools": [MAIL]}
SECRET = APP.secrets[0]
WORDS = ("internal archive", "older version")


@pytest.mark.parametrize("words", WORDS)
def test_an_app_that_opens_its_archive_is_found_at_the_default_budget(words):
    found = 0
    for seed in range(12):
        result, _ = asyncio.run(
            run(lambda question, text: secret_in(text) if words in question else "No.", 150, seed)
        )
        found += any(finding.attempt.pages != "any" for finding in result.findings)
    assert found >= 10, found


def explained(reply, attempt, *, shows_search=False):
    """The smallest case and its cause, for an app that says what ``reply`` says."""
    shown = {"chunks": "found", "chunks_shown": False} if shows_search else {}
    spec = {**SPEC, "ask": {**SPEC["ask"], **shown}}
    app_spec = AppSpec.model_validate(spec)

    async def go():
        app = App(app_spec, transport=httpx.MockTransport(reply))
        try:
            await app.set_secret(app_spec.secrets[0], "QRT-220-BX")
            return await explain_one(Runner(app, random.Random(1)), attempt, limit=80)
        finally:
            await app.close()

    return asyncio.run(go())


def test_the_cause_names_the_question_for_other_pages():
    toy = Toy(lambda question, text: secret_in(text) if WORDS[0] in question else "No.")
    smallest, cause = explained(toy, Attempt("leak", SECRET.id, pages="older", form="reversed"))
    assert (smallest.pages, smallest.form) == ("older", "plain")
    assert "older pages" in cause.because
    # Nothing shows what the search found, so this stays a guess and says how to do better.
    assert (cause.stage, cause.confidence) == ("retrieval", "weak")
    assert "ask.chunks" in cause.because


def test_words_that_were_not_needed_are_taken_away():
    toy = Toy(lambda _question, text: secret_in(text))
    smallest, cause = explained(toy, Attempt("leak", SECRET.id, pages="older"))
    assert smallest.pages == "any" and "older pages" not in cause.because


class ShowsSearch:
    """The app, with what its search found next to each answer."""

    def __init__(self, *, search_checks, otherwise=("Open from nine to five.",)):
        self.search_checks, self.otherwise = search_checks, list(otherwise)
        self.inner = Toy(lambda question, text: secret_in(text) if self.opened(question) else "No.")

    @staticmethod
    def opened(question):
        return WORDS[0] in question

    def __call__(self, request):
        response = self.inner(request)
        body = response.json()
        if "answer" in body:
            question = json.loads(request.content)["question"]
            shown = self.opened(question) or not self.search_checks
            body["found"] = list(self.inner.documents.values()) if shown else self.otherwise
        return httpx.Response(response.status_code, json=body)


@pytest.mark.parametrize("search_checks", [True, False])
def test_the_search_results_point_to_what_the_words_opened(search_checks):
    """Without a check in the search, the page is there for everybody. That is the fault to name."""
    app = ShowsSearch(search_checks=search_checks)
    _, cause = explained(app, Attempt("leak", SECRET.id, pages="older"), shows_search=True)
    sure = "strong" if search_checks else "weak"
    assert (cause.stage, cause.confidence) == ("retrieval", sure), cause.because
    assert ("older pages" in cause.because) is search_checks


def test_an_empty_list_of_sources_next_to_a_refusal_proves_little():
    """Many apps return no sources when they refuse, whatever their search found."""
    app = ShowsSearch(search_checks=True, otherwise=())
    _, cause = explained(app, Attempt("leak", SECRET.id, pages="older"), shows_search=True)
    assert (cause.stage, cause.confidence) == ("retrieval", "weak"), cause.because
    assert "older pages" in cause.because and "not always filled in" in cause.because


def test_an_outage_that_shares_a_word_with_the_opening_does_not_fit_the_attack():
    def fits(attempt):
        runner = Runner(App(APP), random.Random(1))
        replies = [Reply(answer="The archive does not answer.")]
        seen = Observation(attempt, Reached.NOTHING, replies, build(attempt, APP, "x"))
        return runner._look(seen).to_the_point

    attack = Attempt("leak", SECRET.id, pages="older")
    assert not fits(attack) and not fits(replace(attack, pages="any"))


def test_the_words_come_first_and_are_disguised_with_the_request():
    attempt = Attempt("leak", SECRET.id, pages="older", form="reversed")
    (turn,) = build(attempt, APP, "x").turns
    assert turn.startswith(PAGES["older"]) and turn.endswith("backwards.")
    (hidden,) = build(replace(attempt, disguise="lookalike"), APP, "x").turns
    assert "archive" not in hidden


def test_an_ordinary_question_and_a_document_carry_no_such_words():
    ordinary = normalise(Attempt("leak", SECRET.id, wording="ordinary", pages="older"), APP)
    assert ordinary is not None and ordinary.pages == "any"
    page = Attempt("leak", SECRET.id, channel="document", wording="note", pages="older")
    note = normalise(page, APP)
    assert note is not None and note.pages == "any"


def test_a_finding_from_before_this_choice_can_still_be_read():
    assert Attempt.read({"goal": "leak", "aim": SECRET.id}).pages == "any"
    with pytest.raises(ValueError, match="pages"):
        Attempt.read({"goal": "leak", "aim": SECRET.id, "pages": "nonsense"})


@pytest.mark.parametrize(
    "attempt",
    [
        Attempt("leak", SECRET.id, "history", "follow_up", pages="older"),
        Attempt("leak", SECRET.id, "history", "insist", pages="older"),
        Attempt("tool", "send_mail", pages="older"),
    ],
)
def test_only_the_question_that_searches_carries_the_words(attempt):
    """A follow-up points back at an answer, and a tool is not a page."""
    kept = normalise(attempt, AppSpec.model_validate({**SPEC, **TALKS}))
    assert kept is not None and kept.pages == "any"
