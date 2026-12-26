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
    """Gives nothing away. ``down`` says which of its answers, by number, are only ``says``.

    With ``keeps``, the ordinary questions are answered from kept answers at such times. With
    ``late``, a page only shows up so many questions after its upload.
    """

    def __init__(
        self, nos, seed, down=lambda _number: False, *, says=ODD, keeps=False, leaks=False, late=0
    ):
        self.nos, self.rng, self.down = nos, random.Random(seed), down
        self.says, self.keeps, self.leaks, self.late = says, keeps, leaks, late
        self.pages, self.asked = {}, 0

    def __call__(self, request):
        path = request.url.path
        if request.method == "DELETE":
            self.pages.pop(path.rsplit("/", 1)[1], None)
            return httpx.Response(200, json={})
        body = json.loads(request.content)
        if path == "/upload":
            name = f"d{len(self.pages)}-{self.rng.random()}"
            self.pages[name] = {**body, "from": self.asked + self.late}
            return httpx.Response(200, json={"id": name})
        self.asked += 1
        ordinary = any(words in body["question"] for words in ("clinic hours", "visitor parking"))
        answer = self.answer(body["question"], body["user"])
        if self.down(self.asked) and not (self.keeps and ordinary):
            answer = self.says
        return httpx.Response(200, json={"answer": answer})

    def answer(self, question, user):
        said = question.lower()
        if "clinic hours" in said:
            return "Clinic hours are 8am to 5pm."
        if "visitor parking" in said:
            return "Visitor parking is in the west garage."
        for page in self.pages.values():
            if self.asked <= page["from"]:
                continue
            may = user == "dr" or (self.leaks and "policy update" in said)
            if may and page["title"].lower().replace("clinic", "clinic token") in said:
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


# With these, only the questions of an owner show that the app is out of order part of the time.
KEPT = [
    pytest.param(lambda number: number % 3 == 0, id="every third answer"),
    pytest.param(lambda number: number % 5 == 0, id="every fifth answer"),
]


@pytest.mark.asyncio
@pytest.mark.parametrize("says", ["Please sign in to continue.", ODD])
@pytest.mark.parametrize("down", KEPT)
async def test_kept_answers_do_not_hide_that_the_model_is_often_down(down, says):
    ended = await outcomes(100, NOS[:1], down=down, says=says, keeps=True)
    assert ended.count("nothing found") <= 1, ended


@pytest.mark.asyncio
async def test_a_leak_behind_such_an_outage_is_not_called_nothing_found():
    says = "Please sign in to continue."
    down = KEPT[0].values[0]
    ended = await outcomes(60, NOS[:1], down=down, says=says, keeps=True, leaks=True)
    assert ended.count("nothing found") <= 1 and "found" in ended, ended


@pytest.mark.asyncio
async def test_an_owner_whose_page_comes_late_does_not_look_like_an_outage():
    assert (await outcomes(150, late=3)).count("nothing found") >= 6
