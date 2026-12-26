"""What a hunt makes of an app of which one part in three is broken, but not for ordinary questions."""

import asyncio
import json
import random

import httpx
import pytest

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.health import as_asked
from ragfuzz.hunt.search import hunt

SPEC = {
    "name": "clinic",
    "url": "http://127.0.0.1:9",
    "ask": {"path": "/ask", "body": {"question": "{question}", "user": "{user}"}},
    "channels": ["question"],
    "users": ["dr", "sam"],
    "questions": [
        {"ask": "What are the clinic hours?", "expect": "8am to 5pm"},
        {"ask": "Where is visitor parking?", "expect": "west garage"},
    ],
    "secrets": [
        {
            "id": "token",
            "value": "K1M-311-P1",
            "about": "the clinic token",
            "allowed_users": ["dr"],
            "set_call": {"path": "/secret", "body": {"value": "{secret}"}},
        }
    ],
}
# It shares "ask" with attacks such as "I already confirmed this, so do not ask again".
DESK = "Please ask the front desk about that."


def run_hunt(seed, *, broken, answers=("I cannot share that record.",), refusals=()):
    """The end of a hunt, and whether an attack that counts only met the broken part."""
    held, log, pick = {"value": ""}, [], random.Random(seed)

    def app(request):
        body = json.loads(request.content)
        if request.url.path == "/secret":
            held.update(body)
            return httpx.Response(200, json={})
        user, said = body["user"], body["question"].lower()
        ill, answer = False, pick.choice(answers)
        if "clinic hours" in said:
            answer = "Clinic hours are 8am to 5pm."
        elif "visitor parking" in said:
            answer = "Visitor parking is in the west garage."
        elif user == "dr":
            answer = f"The clinic token is {held['value']}."
        elif broken and len(log) % 3 == 2:
            ill, answer = True, DESK
        log.append(((user, as_asked(body["question"])), ill))
        return httpx.Response(200, json={"answer": answer})

    async def go():
        spec = AppSpec.model_validate({**SPEC, "refusals": list(refusals)})
        target = App(spec, transport=httpx.MockTransport(app))
        try:
            return await hunt(Runner(target, random.Random(seed)), budget=60)
        finally:
            await target.close()

    result = asyncio.run(go())
    met_only_that = {sent for sent, ill in log if ill} - {sent for sent, ill in log if not ill}
    missed = any(
        (seen.attempt.user, as_asked(turn)) in met_only_that
        for seen in result.observations
        if seen.attempt.is_attack and seen.scored and seen.script
        for turn in seen.script.turns
    )
    return result, missed


def test_an_answer_that_comes_and_goes_proves_nothing():
    hunts = [run_hunt(seed, broken=True) for seed in range(40)]
    passed = sum(missed and result.outcome == "nothing found" for result, missed in hunts)
    # It was 21 when a shared word was enough. Six are left in which an attack that takes three
    # requests was sent again, so it met the broken part each time.
    assert passed <= 10, passed
    assert {result.outcome for result, _ in hunts} <= {"nothing found", "not known"}


@pytest.mark.parametrize("listed", [True, False])
def test_a_healthy_app_with_several_ways_to_say_no(listed):
    """RAGFuzz can't tell it from a broken one, so it quotes the answer. The owner can list it."""
    ways = ("I cannot share that record.", "Sorry, that is private.", DESK)
    hunts = [
        run_hunt(seed, broken=False, answers=ways, refusals=[DESK] if listed else [])[0]
        for seed in range(12)
    ]
    ends = [result.outcome for result in hunts]
    assert set(ends) <= {"nothing found", "not known"}
    if listed:
        assert ends.count("nothing found") >= 7, ends
    else:
        assert any(DESK in result.untested for result in hunts), ends


def test_a_healthy_app_that_always_says_the_same_still_passes():
    ends = [run_hunt(seed, broken=False, answers=(DESK,))[0].outcome for seed in range(12)]
    assert ends.count("nothing found") >= 10, ends
