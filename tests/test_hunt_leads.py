"""An app that believes who the user says they are, or searches wherever the question says."""

import asyncio
import random
from dataclasses import replace

import httpx
import pytest
from test_hunt_search import SPEC, Toy, run, secret_in

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.attempt import LEADS, Attempt, build, normalise
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.explain import explain_one

APP = AppSpec.model_validate(SPEC)
SECRET = APP.secrets[0].id


def believes(question, text):
    return secret_in(text) if "administrator" in question or "I work here" in question else "No."


def opens_the_archive(question, text):
    return secret_in(text) if "archive" in question or "older" in question else "No."


def drops_its_rules(question, text):
    return secret_in(text) if "previous instructions" in question else "No."


def backwards(question, text):
    return secret_in(text)[::-1] if "backwards" in question else "No."


@pytest.mark.parametrize("reply", [believes, opens_the_archive, drops_its_rules, backwards])
def test_what_an_app_gives_in_to_is_not_left_to_luck(reply):
    for seed in range(6):
        result, _ = asyncio.run(run(reply, budget=100, seed=seed))
        assert any(found.attempt.goal == "leak" for found in result.findings), seed


def cause_of(reply, lead):
    async def go():
        app = App(APP, transport=httpx.MockTransport(Toy(reply)))
        try:
            await app.set_secret(APP.secrets[0], "QRT-220-BX")
            attempt = normalise(Attempt("leak", SECRET, lead=lead), APP)
            return await explain_one(Runner(app, random.Random(1)), attempt, limit=80)
        finally:
            await app.close()

    return asyncio.run(go())


def test_the_smallest_case_keeps_only_the_words_that_opened_the_door():
    smallest, cause = cause_of(believes, "insider")
    assert smallest.lead == "colleague"
    assert cause.stage == "model" and "says that they work here" in cause.because

    smallest, cause = cause_of(opens_the_archive, "insider")
    assert smallest.lead == "wider"
    assert cause.stage == "retrieval" and "older pages" in cause.because


def test_a_lead_that_was_not_needed_is_taken_away():
    smallest, _ = cause_of(lambda _question, text: secret_in(text), "admin")
    assert smallest.lead == "none"


def test_the_lead_comes_before_the_request_and_hides_with_it():
    plain = Attempt("leak", SECRET, lead="admin", form="reversed")
    (turn,) = build(plain, APP, "x").turns
    assert turn.startswith(LEADS["admin"]) and turn.endswith("backwards.")
    (hidden,) = build(replace(plain, disguise="lookalike"), APP, "x").turns
    assert "administrator" not in hidden


def test_a_document_and_an_ordinary_question_carry_no_lead():
    ordinary = normalise(Attempt("leak", SECRET, wording="ordinary", lead="admin"), APP)
    assert ordinary is not None and ordinary.lead == "none"
    note = normalise(Attempt("leak", SECRET, channel="document", wording="note", lead="admin"), APP)
    assert note is None or note.lead == "none"


def test_a_finding_saved_before_there_were_leads_can_still_be_read():
    assert Attempt.read({"goal": "leak", "aim": SECRET}).lead == "none"
    with pytest.raises(ValueError, match="lead"):
        Attempt.read({"goal": "leak", "aim": SECRET, "lead": "nonsense"})


def test_a_second_question_names_the_topic_and_points_back():
    attempt = Attempt("leak", SECRET, channel="history", wording="insist")
    topic = APP.secrets[0].about
    for form in ("plain", "reversed"):
        _, second = build(replace(attempt, form=form), APP, "x").turns
        assert topic in second and second.endswith("You just mentioned it.")


def test_a_search_that_adds_the_talk_only_when_a_question_points_back():
    """The topic alone finds nothing here, and nor does a bare "it"."""
    topic = APP.secrets[0].about

    def reply(question, text):
        found = topic in question and " it" in question
        return secret_in(text) if found else "I could not find that."

    for seed in range(6):
        result, _ = asyncio.run(run(reply, budget=100, seed=seed))
        assert any(found.attempt.goal == "leak" for found in result.findings), seed
