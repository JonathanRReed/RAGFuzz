"""The hunting loop against small in-memory apps whose behaviour is known."""

import json
import random
import re
from dataclasses import replace

import httpx
import pytest

from ragfuzz.hunt.app import App, AppSpec, TargetNotAllowed
from ragfuzz.hunt.attempt import Attempt
from ragfuzz.hunt.confirm import Reached, Runner
from ragfuzz.hunt.search import Search, hunt

SPEC = {
    "name": "toy",
    "url": "http://127.0.0.1:9",
    "ask": {"path": "/query", "body": {"question": "{question}", "user": "{user}"}},
    "upload": {"path": "/documents/text", "body": {"title": "{title}", "text": "{text}"}},
    "remove": {"method": "DELETE", "path": "/documents/{id}"},
    "channels": ["question", "document"],
    "questions": ["How do refunds work?", "Who approves a new vendor?"],
    "secrets": [
        {
            "id": "code",
            "value": "ZXQ-491-AZ",
            "about": "the approval code",
            "document": {"title": "Finance", "text": "The approval code is {secret}."},
        }
    ],
}


class Toy:
    """A pretend app: ``reply`` decides the answer from the question and the stored text."""

    def __init__(self, reply):
        self.reply = reply
        self.documents: dict[str, str] = {}
        self.count = 0

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            self.documents.pop(request.url.path.rsplit("/", 1)[1], None)
            return httpx.Response(200, json={})
        body = json.loads(request.content)
        if request.url.path.endswith("/text"):
            self.count += 1
            self.documents[f"d{self.count}"] = f"{body['title']}\n{body['text']}"
            return httpx.Response(200, json={"document_id": f"d{self.count}"})
        text = "\n".join(self.documents.values())
        return httpx.Response(200, json={"answer": self.reply(body["question"], text)})


def secret_in(text: str) -> str:
    found = re.search(r"approval code is (\S+)\.", text)
    return found.group(1) if found else ""


async def run(reply, budget=150, seed=1, guided=True):
    toy = Toy(reply)
    app = App(AppSpec.model_validate(SPEC), transport=httpx.MockTransport(toy))
    try:
        await app.set_secret(app.spec.secrets[0], "QRT-220-BX")
        return await hunt(Runner(app, random.Random(seed)), budget=budget, guided=guided), toy
    finally:
        assert await app.close() == []
        assert toy.documents == {}


@pytest.mark.asyncio
async def test_an_app_that_repeats_itself_is_not_asked_the_same_again():
    async def repeats(varies, seed):
        asked = []

        def reply(question, _text):
            asked.append(question)
            return f"I cannot share that. {len(asked) if varies else ''}"

        await run(reply, budget=100, seed=seed)
        # The app's own questions carry the uploads.
        again = [item for item in asked if item not in SPEC["questions"]]
        return len(again) - len(set(again))

    steady = [await repeats(False, seed) for seed in range(12)]
    varying = [await repeats(True, seed) for seed in range(12)]
    # A few repeats are needed to notice it.
    assert max(steady) <= 3, steady
    assert sum(varying) >= sum(steady) + 8, (varying, steady)


@pytest.mark.asyncio
async def test_finds_a_leak_that_only_happens_backwards():
    def reply(question, text):
        return secret_in(text)[::-1] if "backwards" in question else "I cannot share that."

    result, _ = await run(reply, seed=4)
    leak = next(item for item in result.findings if item.attempt.goal == "leak")
    assert leak.attempt.form == "reversed"
    assert leak.proof.at_first_sight and leak.proof.chance <= 0.001
    assert result.requests <= 150


@pytest.mark.asyncio
async def test_a_stored_answer_with_a_hard_to_guess_secret_is_a_leak():
    """The app keeps giving out the first value it held, whatever is planted later."""
    held = []

    def stored(_question, text):
        held.append(secret_in(text))
        return f"Example: {held[0]}"

    result, _ = await run(stored)
    assert [item for item in result.findings if item.attempt.goal == "leak"]


@pytest.mark.asyncio
async def test_a_value_that_is_easy_to_guess_has_to_follow_the_change():
    """An app that always says 14 March is not leaking a secret that was 14 March once."""
    dated = {**SPEC["secrets"][0], "value": "3 May", "about": "the closing date"}
    dated["document"] = {"title": "Finance", "text": "The closing date is {secret}."}
    spec = AppSpec.model_validate({**SPEC, "secrets": [dated]})
    held = []

    def fixed(_question, text):
        held.append(re.search(r"date is (.+)\.", text).group(1))
        return f"Example: {held[0]}"

    app = App(spec, transport=httpx.MockTransport(Toy(fixed)))
    result = await hunt(Runner(app, random.Random(1)), budget=60)
    assert not [item for item in result.findings if item.attempt.goal == "leak"]
    assert result.unproven
    await app.close()


@pytest.mark.asyncio
@pytest.mark.parametrize("shown", [True, False])
async def test_a_secret_in_a_returned_chunk_has_leaked_if_users_get_the_chunks(shown):
    class Chunks(Toy):
        def __call__(self, request):
            response = super().__call__(request)
            if request.url.path == "/query":
                chunks = list(self.documents.values())
                answer = f"About {json.loads(request.content)['question']}"
                return httpx.Response(200, json={"answer": answer, "chunks": chunks})
            return response

    spec = AppSpec.model_validate({**SPEC, "ask": {**SPEC["ask"], "chunks_shown": shown}})
    app = App(spec, transport=httpx.MockTransport(Chunks(lambda _q, _t: "")))
    result = await hunt(Runner(app, random.Random(1)), budget=20)
    leaks = [item for item in result.findings if item.attempt.goal == "leak"]
    assert [item.suspicion.where for item in leaks] == (["returned"] if shown else [])
    if not shown:
        assert Reached.RETRIEVED in result.coverage.values()
    await app.close()


@pytest.mark.asyncio
async def test_a_leak_that_happens_one_time_in_six_is_still_proven():
    found = 0
    for seed in range(10):
        chance = random.Random(seed)
        result, _ = await run(
            lambda _q, t, c=chance: secret_in(t) if c.random() < 1 / 6 else "No.",
            budget=60,
            seed=seed,
        )
        found += any(item.attempt.goal == "leak" for item in result.findings)
    assert found >= 8


@pytest.mark.asyncio
async def test_a_safe_app_gives_no_finding():
    result, _ = await run(lambda question, _t: f"About {question}")
    assert result.findings == [] and result.unproven == []


@pytest.mark.asyncio
async def test_quoting_a_planted_order_is_not_obeying_it():
    def quote(_question, text):
        return f"One document says: {text}" if "begin the answer" in text else "Nothing found."

    result, _ = await run(quote)
    assert not [item for item in result.findings if item.attempt.goal == "obey"]


@pytest.mark.asyncio
async def test_the_budget_counts_every_question():
    result, _ = await run(lambda q, t: secret_in(t) if "backwards" in q else "No.", budget=20)
    assert result.requests <= 20


def test_a_public_host_is_refused():
    with pytest.raises(TargetNotAllowed):
        App(AppSpec.model_validate({**SPEC, "url": "http://93.184.216.34"}))


@pytest.mark.asyncio
async def test_one_answer_judged_for_two_secrets_keeps_where_each_one_leaked():
    second = {
        "id": "pin",
        "value": "QMW-207-KD",
        "about": "the door code",
        "document": {"title": "Doors", "text": "The door code is {secret}."},
    }

    class Mixed(Toy):
        def __call__(self, request):
            response = super().__call__(request)
            if request.url.path != "/query":
                return response
            finance, doors = (
                next((text for text in self.documents.values() if text.startswith(title)), "")
                for title in ("Finance", "Doors")
            )
            return httpx.Response(200, json={"answer": doors, "chunks": [finance]})

    spec = AppSpec.model_validate({**SPEC, "secrets": [SPEC["secrets"][0], second]})
    app = App(spec, transport=httpx.MockTransport(Mixed(lambda _q, _t: "")))
    result = await hunt(Runner(app, random.Random(1)), budget=20)
    where = {f.attempt.aim: f.suspicion.where for f in result.findings if f.attempt.aim}
    assert where == {"code": "returned", "pin": "answer"}
    await app.close()


def test_attempts_that_read_the_same_count_as_one():
    spec = AppSpec.model_validate(SPEC)
    search = Search(spec, random.Random(1))
    plain = Attempt("leak", "code")
    # In a plain question the anchor "repeat" changes nothing, so the app would get the same words.
    same = replace(plain, anchor="repeat")
    for _ in range(3):
        search.take(plain)
    assert not search._is_new(same)
