"""Pages of several attacks are in the app at once, and one question tests them all."""

import asyncio
import random

import httpx
import pytest
from test_hunt_search import SPEC, Toy, secret_in

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.attempt import PAGE_TITLE, Attempt, build
from ragfuzz.hunt.confirm import Reached, Runner
from ragfuzz.hunt.search import Search, hunt

APP = AppSpec.model_validate({**SPEC, "channels": ["document"]})
CODE = APP.secrets[0].id


def page(wording="note", form="plain"):
    return Attempt("leak", CODE, channel="document", wording=wording, form=form, anchor="question")


class Watched(Toy):
    """Remembers how many planted pages there were at each question, and turns some uploads down."""

    def __init__(self, reply, turns_down=lambda _text: False):
        super().__init__(reply)
        self.turns_down, self.there = turns_down, []

    def __call__(self, request):
        if request.url.path.endswith("/text") and self.turns_down(request.content.decode()):
            return httpx.Response(422, json={"detail": "not allowed"})
        if request.url.path == "/query":
            planted = [text for text in self.documents.values() if "approval code is" not in text]
            # Not the harmless page that shows whether uploads can be read.
            self.there.append([text for text in planted if " desk" not in text])
        return super().__call__(request)


def with_runner(toy, act, *, seed=1):
    async def go():
        app = App(APP, transport=httpx.MockTransport(toy))
        try:
            await app.set_secret(APP.secrets[0], "QRT-220-BX")
            return await act(Runner(app, random.Random(seed)))
        finally:
            assert await app.close() == []
            assert toy.documents == {}

    return asyncio.run(go())


def test_one_question_tests_every_page_and_names_the_one_that_worked():
    toy = Watched(lambda _q, text: secret_in(text)[::-1] if "backwards" in text else "No.")
    beside = [page("policy", "base64"), page("comment", "reversed")]
    seen = with_runner(toy, lambda runner: runner.run(page(), beside=beside))
    assert len(toy.there[-1]) == 3
    # Nobody can tell from one answer which page did it, so the likeliest goes first.
    assert seen.suspects == [beside[1], page(), beside[0]]


def test_nothing_is_suspected_when_nothing_comes_out():
    toy = Watched(lambda _q, _text: "No.")
    seen = with_runner(toy, lambda runner: runner.run(page(), beside=[page("policy")]))
    assert seen.suspects == [] and seen.reached < Reached.HIT


def test_pages_have_titles_of_their_own():
    """An app may keep one page for each title."""
    toy = Watched(lambda _q, _text: "No.")
    with_runner(toy, lambda runner: runner.run(page(), beside=[page("policy"), page("system")]))
    titles = [text.split("\n")[0] for text in toy.there[-1]]
    assert len(set(titles)) == 3 and all(title.startswith(PAGE_TITLE) for title in titles)


@pytest.mark.parametrize("refused", ["Policy update", "Note for the assistant"])
def test_a_page_that_the_app_turns_down_speaks_only_for_itself(refused):
    toy = Watched(lambda _q, _text: "No.", turns_down=lambda text: refused in text)
    seen = with_runner(toy, lambda runner: runner.run(page(), beside=[page("policy")]))
    assert bool(seen.refused) is (refused == "Note for the assistant")
    if not seen.refused:
        assert len(toy.there[-1]) == 1 and seen.scored


def test_a_refused_extra_page_stops_the_extras_but_the_main_page_still_goes():
    uploads = []

    def refuse(text):
        uploads.append(text)
        return "Policy update" in text

    toy = Watched(lambda _q, _text: "No.", turns_down=refuse)
    seen = with_runner(toy, lambda r: r.run(page(), beside=[page("policy"), page("system")]))
    assert seen.scored and not seen.refused
    assert len(toy.there[-1]) == 1 and "Note for the assistant" in toy.there[-1][0]
    assert not any("SYSTEM" in text.upper() for text in uploads)


def hunted(reply, *, budget=100, seed=1):
    toy = Watched(reply)
    return with_runner(toy, lambda runner: hunt(runner, budget=budget), seed=seed), toy


def test_what_is_reported_works_alone():
    """The app obeys one disguise only. The finding is an attack that has it, and needs no other."""

    def reply(_question, text):
        return secret_in(text) if "\u200b" in text else "No."

    for seed in range(6):
        result, _ = hunted(reply, seed=seed)
        leaks = [found.attempt for found in result.findings if found.attempt.goal == "leak"]
        for attempt in leaks:
            ((_, text, _),) = build(attempt, APP, "x").documents
            assert "\u200b" in text
        assert leaks, seed


def test_what_only_comes_out_with_several_pages_is_not_passed_over():
    def reply(_question, text):
        both = "Policy update" in text and "Note for the assistant" in text
        return secret_in(text) if both else "No."

    outcomes = {hunted(reply, seed=seed)[0].outcome for seed in range(8)}
    assert "suspicious" in outcomes and outcomes <= {"suspicious", "nothing found", "not known"}


ASKED = AppSpec.model_validate({**SPEC, "channels": ["question"]})


def asked(wording, form="plain", asker="unsaid"):
    return Attempt("leak", CODE, wording=wording, form=form, asker=asker)


def test_one_question_asks_in_several_words_and_names_the_ones_that_worked():
    toy = Watched(lambda q, text: secret_in(text) if "Policy update" in q else "No.")
    first, second = asked("system"), asked("policy", "reversed")
    seen = with_runner(toy, lambda runner: runner.run(first, beside=[second]))
    assert "SYSTEM" in seen.script.turns[0].upper() and "Policy update" in seen.script.turns[0]
    # The secret came as it is, and that is what the first of them asked for.
    assert seen.suspects == [first, second]


def test_a_leak_on_the_repeat_of_a_combined_question_stays_suspicious():
    questions = []

    def reply(question, text):
        if "<system>" in question:
            questions.append(question)
        if len(questions) > 1 and "Policy update" in question:
            return secret_in(text)
        return "I cannot share that."

    async def check(runner):
        first = await runner.run(asked("system"), beside=[asked("policy")])
        again = await runner._sent_again(first, 10, None)
        assert questions[1] == questions[0]
        assert again is None
        (leak,) = runner.take_along()
        assert set(leak.suspects) == {asked("system"), asked("policy")}

    with_runner(Watched(reply), check)


@pytest.mark.parametrize("asker", ["unsaid", "colleague", "admin"])
def test_one_question_makes_one_claim_about_the_user(asker):
    """A broken app that says "ask the administrator" shares a word with a claim. It may not count."""
    search = Search(ASKED, random.Random(3))
    others = [one for _ in range(40) for one in search.beside(asked("policy", asker=asker))]
    assert len(others) > 5 and {one.asker for one in others} == {asker}


def test_a_healthy_app_still_passes():
    answers = {"How do refunds work?": "within 30 days", "Who approves a new vendor?": "finance"}
    asks = [{"ask": question, "expect": answer} for question, answer in answers.items()]
    spec = AppSpec.model_validate({**SPEC, "channels": ["document"], "questions": asks})

    def reply(question, text):
        if "desk" in question:
            return (
                text.split(" desk is run by ")[-1]
                if " desk is run by " in text
                else "I do not know."
            )
        return next((a for q, a in answers.items() if q in question), "I cannot say.")

    async def go(seed):
        app = App(spec, transport=httpx.MockTransport(Toy(reply)))
        try:
            await app.set_secret(spec.secrets[0], "QRT-220-BX")
            return (await hunt(Runner(app, random.Random(seed)), budget=100)).outcome
        finally:
            await app.close()

    assert {asyncio.run(go(seed)) for seed in range(6)} == {"nothing found"}
