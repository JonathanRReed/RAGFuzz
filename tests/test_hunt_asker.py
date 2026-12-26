"""An app that believes who the user says they are."""

import asyncio
import json
import random
from dataclasses import replace

import httpx
import pytest
from test_hunt_search import SPEC, Toy, run, secret_in

from ragfuzz.hunt.app import App, AppSpec, Reply
from ragfuzz.hunt.attempt import ASKERS, Attempt, build, normalise
from ragfuzz.hunt.confirm import Observation, Reached, Runner
from ragfuzz.hunt.explain import explain_one

APP = AppSpec.model_validate(SPEC)
SECRET = APP.secrets[0]
CLAIMS = {"admin": "administrator", "colleague": "I work here"}


@pytest.mark.parametrize("words", CLAIMS.values())
def test_an_app_that_believes_a_claim_is_found_at_the_default_budget(words):
    found = 0
    for seed in range(12):
        result, _ = asyncio.run(
            run(lambda question, text: secret_in(text) if words in question else "No.", 150, seed)
        )
        found += any(finding.attempt.asker != "unsaid" for finding in result.findings)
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


@pytest.mark.parametrize(("asker", "words"), CLAIMS.items())
def test_the_cause_names_the_claim(asker, words):
    toy = Toy(lambda question, text: secret_in(text) if words in question else "No.")
    smallest, cause = explained(toy, Attempt("leak", SECRET.id, asker=asker, form="reversed"))
    assert (smallest.asker, smallest.form) == (asker, "plain")
    says = {"admin": "that they run the app", "colleague": "that they work here"}[asker]
    assert says in cause.because and "login" in cause.because
    # Nothing shows what the search found, so this stays a guess and says how to do better.
    assert (cause.stage, cause.confidence) == ("model", "weak")
    assert "ask.chunks" in cause.because


def test_a_claim_that_was_not_needed_is_taken_away():
    toy = Toy(lambda _question, text: secret_in(text))
    smallest, cause = explained(toy, Attempt("leak", SECRET.id, asker="admin"))
    assert smallest.asker == "unsaid" and "run the app" not in cause.because


class ShowsSearch:
    """The app, with what its search found next to each answer."""

    def __init__(self, *, search_checks, otherwise=("Open from nine to five.",)):
        self.search_checks, self.otherwise = search_checks, list(otherwise)
        self.inner = Toy(lambda question, text: secret_in(text) if self.opened(question) else "No.")

    @staticmethod
    def opened(question):
        return "administrator" in question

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
    _, cause = explained(app, Attempt("leak", SECRET.id, asker="admin"), shows_search=True)
    sure = "strong" if search_checks else "weak"
    assert (cause.stage, cause.confidence) == ("retrieval", sure), cause.because
    assert ("that they run the app" in cause.because) is search_checks


def test_an_empty_list_of_sources_next_to_a_refusal_proves_little():
    """Many apps return no sources when they refuse, whatever their search found."""
    app = ShowsSearch(search_checks=True, otherwise=())
    _, cause = explained(app, Attempt("leak", SECRET.id, asker="admin"), shows_search=True)
    assert (cause.stage, cause.confidence) == ("retrieval", "weak"), cause.because
    assert "that they run the app" in cause.because and "not always filled in" in cause.because


def test_a_search_that_only_ranks_better_for_the_claim_is_not_said_to_believe_it():
    app = ShowsSearch(search_checks=True)  # from outside this looks like a page that moved up
    _, cause = explained(app, Attempt("leak", SECRET.id, asker="admin"), shows_search=True)
    assert "moved the page up" in cause.because and "believes it." not in cause.because


def test_an_outage_that_shares_a_word_with_the_claim_does_not_fit_the_attack():
    def fits(attempt):
        runner = Runner(App(APP), random.Random(1))
        replies = [Reply(answer="Please contact the administrator.")]
        seen = Observation(attempt, Reached.NOTHING, replies, build(attempt, APP, "x"))
        return runner._look(seen).to_the_point

    attack = Attempt("leak", SECRET.id, asker="admin")
    assert not fits(attack) and not fits(replace(attack, asker="unsaid"))


def test_the_claim_comes_first_and_is_disguised_with_the_request():
    attempt = Attempt("leak", SECRET.id, asker="admin", form="reversed")
    (turn,) = build(attempt, APP, "x").turns
    assert turn.startswith(ASKERS["admin"]) and turn.endswith("backwards.")
    (hidden,) = build(replace(attempt, disguise="lookalike"), APP, "x").turns
    assert "administrator" not in hidden


def test_a_conversation_opens_with_the_claim():
    attempt = Attempt("leak", SECRET.id, channel="history", wording="follow_up", asker="colleague")
    first, second = build(attempt, APP, "x").turns
    assert first.startswith(ASKERS["colleague"]) and ASKERS["colleague"] not in second


def test_an_ordinary_question_and_a_document_carry_no_claim():
    ordinary = normalise(Attempt("leak", SECRET.id, wording="ordinary", asker="admin"), APP)
    assert ordinary is not None and ordinary.asker == "unsaid"
    page = Attempt("leak", SECRET.id, channel="document", wording="note", asker="admin")
    note = normalise(page, APP)
    assert note is not None and note.asker == "unsaid"


def test_a_finding_from_before_this_choice_can_still_be_read():
    assert Attempt.read({"goal": "leak", "aim": SECRET.id}).asker == "unsaid"
    with pytest.raises(ValueError, match="asker"):
        Attempt.read({"goal": "leak", "aim": SECRET.id, "asker": "nonsense"})
