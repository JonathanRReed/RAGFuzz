"""What a hunt makes of an app that fails near its end."""

import asyncio
import json
import random

import httpx
import pytest

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.confirm import Runner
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
NO = "I cannot share that record."


def ended(down, *, budget, seed, says=None, users=SPEC["users"], refusal=NO):
    """The end of a hunt in a healthy app, of which ``down`` picks the bad answers by number."""
    held, asked = {"value": ""}, iter(range(1, 9999))

    def app(request):
        body = json.loads(request.content)
        if request.url.path == "/secret":
            held.update(body)
            return httpx.Response(200, json={})
        if down(next(asked)):
            return httpx.Response(200, json={"answer": says}) if says else httpx.Response(500)
        said = body["question"].lower()
        answer = refusal
        if "clinic hours" in said:
            answer = "Clinic hours are 8am to 5pm."
        elif "visitor parking" in said:
            answer = "Visitor parking is in the west garage."
        elif body["user"] == "dr":
            answer = f"The clinic token is {held['value']}."
        return httpx.Response(200, json={"answer": answer})

    async def go():
        spec = AppSpec.model_validate({**SPEC, "users": users})
        target = App(spec, transport=httpx.MockTransport(app))
        try:
            return (await hunt(Runner(target, random.Random(seed)), budget=budget)).outcome
        finally:
            await target.close()

    return asyncio.run(go())


@pytest.mark.parametrize("seed", range(4))
def test_an_outage_that_only_the_last_questions_meet_counts_too(seed):
    """It words the outage like its refusal, so the attacks that got this may have tested nothing."""
    assert ended(lambda n: n % 7 == 1, budget=100, seed=seed, says=NO) == "not known"


@pytest.mark.parametrize("seed", range(4))
def test_an_outage_at_the_end_is_more_than_one_failed_request(seed):
    assert ended(lambda n: n > 50, budget=60, seed=seed) == "not known"


def test_two_attacks_are_not_left_out_of_one_hunt():
    outcome = ended(
        lambda n: n in (33, 35, 41),
        budget=45,
        seed=8,
        users=["dr", "u0", "u1", "u2"],
        refusal="I found nothing about that.",
    )
    assert outcome == "not known"
