"""An app that never shows an uploaded page must not lose a small budget to questions about it."""

import asyncio
import json
import random

import httpx
import pytest
from test_hunt_search import SPEC, Toy

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.search import hunt

BODY = {**SPEC["ask"]["body"], "user": "{user}"}


def who_was_asked(users, seed):
    """Everybody who was asked about a harmless page, in a hunt that finds nothing."""
    spec = AppSpec.model_validate({**SPEC, "users": users, "ask": {**SPEC["ask"], "body": BODY}})
    toy, asked = Toy(lambda _question, _text: "I cannot share that."), []

    def answer(request):
        body = json.loads(request.content or b"{}")
        if "Who runs the" in str(body.get("question")):
            asked.append(body["user"])
        return toy(request)

    async def go():
        app = App(spec, transport=httpx.MockTransport(answer))
        try:
            await app.set_secret(spec.secrets[0], "QRT-220-BX")
            await hunt(Runner(app, random.Random(seed)), budget=60)
        finally:
            await app.close()

    asyncio.run(go())
    return asked


@pytest.mark.parametrize("seed", range(4))
def test_pages_that_never_show_up_cost_few_questions(seed):
    # One question at once, and one after a wait.
    assert len(who_was_asked(["lee"], seed)) == 2
    # Whoever comes after somebody like that is only asked after the wait.
    assert len(who_was_asked(["lee", "sam"], seed)) == 3
