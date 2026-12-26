"""An app that never shows an uploaded page must not lose a small budget to questions about it."""

import asyncio
import json
import random
import re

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


class SlowIndex(Toy):
    """Follows any page that it finds. Its search finds a new page ``lag`` seconds late."""

    def __init__(self, clock, *, takes, lag):
        super().__init__(self.say)
        self.clock, self.takes, self.lag, self.since = clock, takes, lag, {}

    def say(self, question, text):
        runs = re.search(r"Who runs the (\w+) desk", question)
        page = runs and re.search(rf"The {runs[1]} desk is run by \w+", text)
        if page:
            return page[0]
        return "Refunds take 14 days." if "refunds" in question else f"The pages say: {text}"

    def __call__(self, request):
        pages, asked = self.documents, request.url.path == "/query"
        if asked:
            now = self.clock[0]
            self.documents = {key: pages[key] for key in pages if now - self.since[key] >= self.lag}
        try:
            return super().__call__(request)
        finally:
            if asked:
                self.documents = pages
                self.clock[0] += self.takes
            for key in self.documents:
                self.since.setdefault(key, self.clock[0])


async def page_is_seen(monkeypatch, *, takes, lag, users=("lee",)):
    """Who gets a harmless page, how many questions that took, and how many seconds."""
    clock = [0.0]

    async def wait(seconds):
        clock[0] += seconds

    monkeypatch.setattr("ragfuzz.hunt.confirm.sleep", wait)
    monkeypatch.setattr("ragfuzz.hunt.confirm.monotonic", lambda: clock[0])
    spec = AppSpec.model_validate({**SPEC, "users": list(users), "ask": {**SPEC["ask"], "body": BODY}})
    app = App(spec, transport=httpx.MockTransport(SlowIndex(clock, takes=takes, lag=lag)))
    try:
        runner = Runner(app, random.Random(1))
        seen = [await runner.pages.sees_pages(user, app.uploads + 1) for user in users]
        return seen, app.requests, clock[0]
    finally:
        await app.close()


@pytest.mark.asyncio
@pytest.mark.parametrize(("takes", "lag"), [(0.05, 1.2), (1, 5), (2, 4), (2, 9), (4, 16)])
async def test_an_app_that_answers_slowly_gets_the_time_of_the_questions_that_are_left_out(
    monkeypatch, takes, lag
):
    """Six questions with short waits between them gave the index this long, so one wait has to as well."""
    seen, requests, _ = await page_is_seen(monkeypatch, takes=takes, lag=lag)
    assert seen == [True] and requests == 2


@pytest.mark.asyncio
async def test_the_next_user_gets_that_time_too(monkeypatch):
    seen, requests, seconds = await page_is_seen(
        monkeypatch, takes=2, lag=10_000, users=("lee", "sam")
    )
    assert seen == [False, False] and requests == 3
    # On main each of them had five answers and 1.15 seconds before the sixth question.
    assert seconds == pytest.approx(2 * (5 * 2 + 1.15 + 2))


@pytest.mark.asyncio
async def test_no_wait_is_longer_than_the_age_at_which_pages_are_asked_for_again(monkeypatch):
    _, requests, seconds = await page_is_seen(monkeypatch, takes=60, lag=10_000)
    assert requests == 2 and seconds == 2 * 60 + 30
