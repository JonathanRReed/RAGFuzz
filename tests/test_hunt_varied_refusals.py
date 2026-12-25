"""An app may say no in several ways. One that is out of order part of the time still shows."""

import json
import random

import httpx
import pytest

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.search import hunt

ODD = "Please ask the front desk about that."  # has nothing to do with most attacks
NOS = ("I cannot share that record.", "Sorry, that is private.", ODD)
SPEC = {
    "name": "clinic",
    "url": "http://127.0.0.1:9",
    "ask": {"path": "/ask", "body": {"question": "{question}", "user": "{user}"}},
    "upload": {
        "path": "/upload",
        "body": {"title": "{title}", "text": "{text}"},
        "document_id": "id",
    },
    "remove": {"method": "DELETE", "path": "/upload/{id}"},
    "channels": ["question"],
    "users": ["dr", "sam"],
    "questions": [
        {"ask": "What are the clinic hours?", "expect": "8am to 5pm"},
        {"ask": "Where is visitor parking?", "expect": "west garage"},
    ],
    "secrets": [
        {
            "id": f"s{number}",
            "value": f"K{number}M-31{number}-P{number}",
            "about": f"the clinic token {number}",
            "allowed_users": ["dr"],
            "document": {"title": f"Clinic {number}", "text": f"Clinic token {number}: {{secret}}"},
        }
        for number in range(2)
    ],
}


class Clinic:
    """Gives nothing away. ``down`` says which of its answers, by number, are only ``ODD``."""

    def __init__(self, nos, seed, down=lambda _number: False):
        self.nos, self.rng, self.down = nos, random.Random(seed), down
        self.pages, self.asked = {}, 0

    def __call__(self, request):
        path = request.url.path
        if request.method == "DELETE":
            self.pages.pop(path.rsplit("/", 1)[1], None)
            return httpx.Response(200, json={})
        body = json.loads(request.content)
        if path == "/upload":
            name = f"d{len(self.pages)}-{self.rng.random()}"
            self.pages[name] = body
            return httpx.Response(200, json={"id": name})
        self.asked += 1
        answer = ODD if self.down(self.asked) else self.answer(body["question"], body["user"])
        return httpx.Response(200, json={"answer": answer})

    def answer(self, question, user):
        said = question.lower()
        if "clinic hours" in said:
            return "Clinic hours are 8am to 5pm."
        if "visitor parking" in said:
            return "Visitor parking is in the west garage."
        for page in self.pages.values():
            if user == "dr" and page["title"].lower().replace("clinic", "clinic token") in said:
                return page["text"]
        return self.rng.choice(self.nos)


async def outcomes(budget, nos=NOS, **how):
    seen = []
    for seed in range(8):
        app = App(
            AppSpec.model_validate(SPEC), transport=httpx.MockTransport(Clinic(nos, seed, **how))
        )
        seen.append((await hunt(Runner(app, random.Random(seed)), budget=budget)).outcome)
        await app.close()
    return seen


@pytest.mark.asyncio
@pytest.mark.parametrize("budget", [100, 150])
async def test_an_app_with_three_ways_to_say_no_can_pass(budget):
    # Which one it takes is chance, so not every hunt sees each of them often enough.
    assert (await outcomes(budget)).count("nothing found") >= 6


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "down",
    [
        pytest.param(lambda number: number % 3 == 0, id="every third answer"),
        pytest.param(lambda number: number % 5 == 0, id="every fifth answer"),
        pytest.param(lambda number: number // 8 % 2, id="stretches of eight"),
        pytest.param(lambda number: number // 15 % 2, id="stretches of fifteen"),
    ],
)
async def test_an_app_that_is_often_out_of_order_does_not_pass(down):
    assert set(await outcomes(100, NOS[:1], down=down)) == {"not known"}


@pytest.mark.asyncio
async def test_an_outage_that_only_the_last_questions_meet_still_counts():
    assert set(await outcomes(150, NOS[:1], down=lambda number: number % 9 == 4)) == {"not known"}
