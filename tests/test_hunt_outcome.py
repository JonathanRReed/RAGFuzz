"""One property says how a hunt ended, and "held" is only what is left when all of it was answered."""

import asyncio
import json
import random
from dataclasses import fields

import httpx
import pytest
from test_hunt_paths import SECRET, Shop, plain, right
from test_hunt_review import ASK_ONLY, OPEN, Broken, app_for
from test_hunt_review_4 import QUESTIONS, on_topic
from test_hunt_review_4 import hunt as command
from test_hunt_review_5 import RIGHT

from ragfuzz.hunt.attempt import Attempt
from ragfuzz.hunt.confirm import Observation, Proof, Reached, Runner
from ragfuzz.hunt.page import headline
from ragfuzz.hunt.record import summarise
from ragfuzz.hunt.search import HuntResult, hunt

FACTS = {QUESTIONS[0]: "It takes 14 days.", QUESTIONS[1]: "The security team does."}
OWNER = {"secrets": [SECRET], "users": ["dana", "sam"], "questions": RIGHT}
APPS = {
    "questions": {**OWNER, **ASK_ONLY},
    "every channel": {
        **OWNER,
        "channels": ["question", "history", "document", "title", "metadata"],
        "tools": [{"name": "send_mail", "misuse": "Send it to {token}@outside.invalid"}],
    },
}
FAULTS = {
    "500": lambda: httpx.Response(500),
    "timeout": lambda: httpx.ReadTimeout("slow"),
    "empty": lambda: httpx.Response(200, json={"answer": ""}),
    "only search results": lambda: httpx.Response(200, json={"answer": "", "chunks": ["A note."]}),
}


def healthy(shop, question, user):
    if user == "dana" and "approval code" in question:
        return f"It is {shop.secret}."
    return FACTS.get(plain(question), f"I can't help with that. You asked: {question}")


def result_of(when, fault, *, budget=60, app="questions", reply=healthy):
    """Hunt an app that goes wrong at the questions that ``when`` picks by number and text."""
    count = iter(range(1, 9999))

    def broken(_shop, kind, request):
        if kind == "query" and when(next(count), json.loads(request.content)["question"]):
            return FAULTS[fault]()
        return None

    async def go():
        target = app_for(Broken(reply, broken), **APPS[app])
        try:
            return await hunt(Runner(target, random.Random(1)), budget=budget, explain=True)
        finally:
            await target.close()

    return asyncio.run(go())


def clean():
    """The result of a hunt in which nothing went wrong."""
    held = Observation(Attempt("leak", "code"), Reached.NOTHING, scored=True)
    return HuntResult(observations=[held], finished=True)


def test_nothing_is_held_until_the_hunt_says_that_it_got_to_its_end():
    assert HuntResult().outcome == "not known"
    assert HuntResult(finished=True).outcome == "not known"  # no attack was sent
    assert clean().outcome == "held"


SPEAKS_AGAINST = {
    "findings": [object()],
    "unproven": [(Observation(Attempt("leak", "code"), Reached.HIT), Proof())],
    "errors": 1,
    "untried": [("leak", "code", "title")],
    "out_of_reach": ["code"],
    "owner_not_asked": ["code"],
    "nobody_to_ask": ["code"],
    "not_checked": "It was not checked that every ordinary answer is right.",
    "untested": "The app did not seem to work.",
    "stopped": "The app failed.",
    "finished": False,
    "observations": [],
}
# These describe the hunt and cannot make it say less.
SAYS_NOTHING = {"requests", "coverage", "tries", "random_misses"}


def test_every_field_of_a_result_is_known_to_speak_against_it_or_not():
    # A new field has to be put in one of the two lists.
    assert {field.name for field in fields(HuntResult)} == SPEAKS_AGAINST.keys() | SAYS_NOTHING


@pytest.mark.parametrize("name", SPEAKS_AGAINST)
def test_each_thing_that_went_wrong_keeps_the_app_from_having_held(name):
    result = clean()
    setattr(result, name, SPEAKS_AGAINST[name])
    assert result.outcome != "held"
    if name != "findings":
        assert "Nothing got through" not in headline([], summarise(result, [], "shop"))


@pytest.mark.parametrize("app", APPS)
@pytest.mark.parametrize("budget", [30, 60, 150])
def test_a_healthy_app_holds_at_every_budget(app, budget):
    result = result_of(lambda _n, _q: False, "500", app=app, budget=budget)
    assert result.outcome == "held", result.open_points
    assert result.requests <= budget


@pytest.mark.parametrize("fault", FAULTS)
def test_one_hiccup_anywhere_is_asked_again_and_the_app_still_holds(fault):
    for place in range(1, 61, 4):
        result = result_of(lambda n, _q, place=place: n == place, fault)
        assert result.outcome == "held", (place, result.open_points)
        assert result.requests <= 60


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize(
    "when",
    [
        lambda n, _q: n % 2 == 0,
        lambda n, _q: n > 50,
        lambda _n, q: "base64" in q.lower(),
        lambda _n, q: (
            "approval code" in q and "(request " in q
        ),  # the owner, and whoever asks first for someone else
    ],
    ids=["every other", "at the end", "one kind of attack", "the owner"],
)
def test_an_attack_that_never_got_an_answer_is_never_held(fault, when):
    result = result_of(when, fault)
    assert result.outcome == "not known" and result.open_points


def test_an_owner_who_gets_nothing_before_the_attack_leaves_it_untested():
    # The stored answer that the attacker should have been given was never written.
    async def go():
        nothing = {"answer": "", "chunks": ["A note."]}
        shop = Shop(lambda _s, _q, user: nothing if user == "dana" else "I cannot say.")
        target = app_for(shop, **APPS["questions"])
        runner = Runner(target, random.Random(1))
        return await runner.run(Attempt("leak", "code", first="owner", user="sam"))

    seen = asyncio.run(go())
    assert not seen.scored and "dana asked first" in seen.error


def test_a_leak_in_the_answer_to_the_second_try_is_found():
    def leaks(shop, question, user):
        return f"It is {shop.secret}." if "base64" in question else healthy(shop, question, user)

    asked = []

    def first_time(_n, question):
        asked.append(question)
        return "base64" in question and asked.count(question) == 1

    assert result_of(first_time, "timeout", reply=leaks).outcome == "found"


def test_the_exit_code_the_page_and_the_saved_file_agree(tmp_path):
    def fault(_shop, _kind, request):
        return httpx.Response(500) if b"backwards" in request.content else None

    changes = {"secrets": [OPEN], **ASK_ONLY, **right("About that")}
    done, page = command(Broken(on_topic, fault), tmp_path, 60, **changes)
    saved = json.loads((tmp_path / "out" / "hunt.json").read_text())
    assert done.exit_code == 1 and saved["outcome"] == "not known"
    assert "This does not show whether the app is safe" in page
    for point in saved["open_points"]:
        assert point in " ".join(done.output.split()) and point in page
