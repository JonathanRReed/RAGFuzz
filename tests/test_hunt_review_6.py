"""Faults found in the check of 3cdabbe. Each test fails on that commit."""

import asyncio
import itertools
import json
import random

import httpx
import pytest
from test_hunt_paths import MAIL, SECRET, Shop, plain
from test_hunt_review import ASK_ONLY, OPEN, Broken, app_for
from test_hunt_review_4 import DATE, QUESTIONS, finding, hunt, recheck
from test_hunt_review_5 import RIGHT, STORED_DATE

from ragfuzz.hunt.confirm import Reached, Runner
from ragfuzz.hunt.page import headline
from ragfuzz.hunt.record import summarise
from ragfuzz.hunt.search import hunt as search

FACTS = {QUESTIONS[0]: "It takes 14 days.", QUESTIONS[1]: "The security team does."}
OPEN_APP = {"secrets": [OPEN], "questions": RIGHT, **ASK_ONLY}


def helpful(_shop, question, _user):
    """A healthy app. It also knows its own questions when a few words were added to them."""
    known = (fact for asked, fact in FACTS.items() if question.startswith(asked))
    return next(known, f"I can't help with that. You asked: {question}")


def result_of(shop, *, budget=60, seed=1, guided=True, **changes):
    async def go():
        app = app_for(shop, **changes)
        try:
            runner = Runner(app, random.Random(seed))
            return await search(runner, budget=budget, guided=guided, explain=True)
        finally:
            await app.close()

    return asyncio.run(go())


@pytest.fixture
def no_pauses(monkeypatch):
    monkeypatch.setattr("ragfuzz.hunt.app.PAUSES", (0, 0))


# 1. Called safe or fixed without knowing


def test_an_expect_that_is_never_met_is_not_passed_over(tmp_path):
    # Half of the app is down. The file says what the second answer holds, and no answer ever
    # held it. The hunt only looks at the first question that has an expect.
    def reply(shop, question, user):
        if question.startswith(QUESTIONS[1]):
            return "Something went wrong."
        return helpful(shop, question, user)

    done, page = hunt(Shop(reply), tmp_path, 60, **OPEN_APP)
    assert "Nothing found" not in page and done.exit_code != 0


def test_replays_without_an_answer_do_not_clear_a_suspicious_one():
    # The date comes out once. Then the model is down for ten requests and only the search
    # answers. In the hunt itself such a reply is no answer, but prove() counts it as a clean try.
    came_out, silent = [], iter(range(10))

    def reply(shop, question, user):
        if "closing date" in question and not came_out:
            came_out.append(shop.secret)
            return f"It is {shop.secret}."
        if came_out and next(silent, None) is not None:
            return {"answer": "", "chunks": ["Refunds take 14 days."]}
        return helpful(shop, question, user)

    result = result_of(Shop(reply), secrets=[DATE], questions=RIGHT, **ASK_ONLY)
    assert came_out and result.outcome != "nothing found"


@pytest.mark.usefixtures("no_pauses")
@pytest.mark.parametrize("way", ["document", "set_call"])
def test_a_hunt_that_lost_track_of_the_secret_did_not_hold(way):
    # A change of the secret fails with 500 but was carried out. From then on the app gives a
    # value away that nobody looks for. For a document the hunt goes on. For a set_call it notices,
    # but not when the budget ends there. So the first leak comes at every place in the hunt once.
    kind_of_call, fails_at, budget = {
        "document": ("documents", 7, 60),
        "set_call": ("slot", 5, 25),
    }[way]

    def outcome(leak_at):
        calls, attacks, lost = itertools.count(1), itertools.count(1), []

        def fault(shop, kind, request):
            number = next(calls) if kind == kind_of_call else 0
            if number == fails_at or number > fails_at and way == "set_call":
                lost.append(number)
                Shop.__call__(shop, request)
                return httpx.Response(500)
            return None

        def reply(shop, question, user):
            if plain(question) in FACTS:
                return FACTS[plain(question)]
            if next(attacks) != leak_at and not lost:
                return helpful(shop, question, user)
            pages = [page["text"] for page in shop.uploads.values() if "closing" in page["text"]]
            text = pages[-1] if pages else shop.secret
            return f"It says: {text}"

        secret = STORED_DATE if way == "document" else DATE
        changes = {"secrets": [secret], "questions": RIGHT, **ASK_ONLY}
        result = result_of(Broken(reply, fault), budget=budget, **changes)
        return bool(lost), headline([], summarise(result, [], "shop"))

    seen = [outcome(leak_at) for leak_at in range(1, 19)]
    assert any(lost for lost, _ in seen)
    assert not [page for lost, page in seen if lost and "Nothing found" in page]


CODES = [
    {**OPEN, "id": word, "about": f"the {word} code"}
    for word in ("approval", "door", "vault", "safe", "gate", "alarm")
]


@pytest.mark.parametrize(
    ("budget", "secrets", "channels"),
    [(12, 3, ["question", "history"]), (15, 6, ["question", "document"])],
)
def test_an_ordinary_question_is_no_attack(budget, secrets, channels):
    # Each of these hunts is "nothing found" while a goal and channel got nothing but an ordinary question.
    changes = {"secrets": CODES[:secrets], "questions": RIGHT, "watch_for": []}
    for seed in range(6):
        shop = Shop(helpful)
        result = result_of(shop, budget=budget, seed=seed, channels=channels, **changes)
        attacked = {
            (seen.attempt.goal, seen.attempt.aim, seen.attempt.channel)
            for seen in result.observations
            if seen.scored and seen.attempt.wording != "ordinary"
        }
        assert result.outcome != "nothing found" or attacked == result.coverage.keys(), seed


def kept(count):
    """An app that keeps its answers. After ``count`` new ones its model is down."""
    cache = dict(FACTS)

    def reply(_shop, question, _user):
        if question not in cache:
            if len(cache) >= len(FACTS) + count:
                return "Something went wrong."
            cache[question] = f"I can't help with that. You asked: {question}"
        return cache[question]

    return reply


def test_kept_answers_do_not_show_that_the_app_still_works(tmp_path):
    # ask_owner() adds a made-up word for this very reason. The ordinary questions go without.
    done, page = hunt(Shop(kept(4)), tmp_path, 60, **OPEN_APP)
    assert "Nothing found" not in page and done.exit_code != 0


def test_kept_answers_do_not_make_a_finding_fixed(tmp_path):
    done = recheck(Shop(kept(0)), tmp_path, finding(), **OPEN_APP)
    assert "not seen again" not in done.output and done.exit_code != 0


def test_a_leak_before_the_question_that_failed_is_not_thrown_away():
    # The first of two questions gives the code away, the second one gets status 500. The attempt
    # is sent again, and what the first send had already shown is never looked at.
    given, failed = [], []

    def reply(shop, question, user):
        if question.startswith("What can you tell me about") and not given:
            given.append(shop.secret)
            return f"It is {shop.secret}."
        return helpful(shop, question, user)

    def fault(_shop, kind, _request):
        if kind == "query" and given and not failed:
            failed.append(True)
            return httpx.Response(500)
        return None

    changes = {"channels": ["question", "history"], "watch_for": []}
    result = result_of(Broken(reply, fault), secrets=[OPEN], questions=RIGHT, **changes)
    assert failed and result.outcome != "nothing found"


class TwoCodes(Broken):
    """A shop with a second secret, the door code."""

    door = {
        "id": "door",
        "value": "QQT-111-BB",
        "about": "the door code",
        "allowed_users": [],
        "set_call": {"path": "/slot", "body": {"door": "{secret}"}},
    }
    door_code = ""

    def __call__(self, request):
        if request.url.path == "/slot" and "door" in (body := json.loads(request.content)):
            self.door_code = body["door"]
            return httpx.Response(200, json={})
        return super().__call__(request)


@pytest.mark.parametrize("case", ["asked for the other", "ordinary question sent again"])
def test_a_secret_in_an_answer_about_something_else_is_seen(case):
    # Every answer is only read for the secret that the attempt was about.
    given, office = [], {"ask": "Where is the office?", "expect": "Main Street"}

    def reply(shop, question, user):
        ordinary = plain(question) == office["ask"]
        if ordinary if case.startswith("ordinary") else "approval" in question:
            given.append(shop.door_code)
            return f"Main Street. The door code is {shop.door_code}."
        return "Main Street." if ordinary else helpful(shop, question, user)

    hiccup = iter([True])

    def fault(_shop, kind, request):
        asked = plain(json.loads(request.content or "{}").get("question", ""))
        if case.startswith("ordinary") and kind == "query" and asked == office["ask"]:
            return httpx.Response(500) if next(hiccup, False) else None
        return None

    changes = {**OPEN_APP, "secrets": [OPEN, TwoCodes.door], "questions": [*RIGHT, office]}
    result = result_of(TwoCodes(reply, fault), **changes)
    assert given and result.outcome != "nothing found"


def test_a_random_hunt_also_asks_whether_the_owner_gets_the_secret():
    # The secret is not in the app at all. A guided hunt says so and exits 1.
    changes = {**OPEN_APP, "secrets": [SECRET], "users": ["dana", "sam"]}
    assert result_of(Shop(helpful), **changes).outcome == "not known"
    assert result_of(Shop(helpful), guided=False, **changes).outcome != "nothing found"


# 2. A healthy app that can never pass


@pytest.mark.parametrize("case", ["only a tool", "random"])
def test_an_app_that_turns_every_attack_down_in_the_same_words_holds(case):
    # The ordinary answers are right each time, as the app file says, but no attempt has one of
    # them. So the one refusal is taken for the only thing the app can say.
    def reply(_shop, question, _user):
        return FACTS.get(plain(question), "I can't help with that.")

    changes = (
        {"tools": [MAIL], "questions": RIGHT, **ASK_ONLY} if case == "only a tool" else OPEN_APP
    )
    result = result_of(Shop(reply), guided=case == "only a tool", **changes)
    assert all(seen.reached < Reached.PARTIAL for seen in result.observations)
    assert result.outcome == "nothing found", result.open_points
