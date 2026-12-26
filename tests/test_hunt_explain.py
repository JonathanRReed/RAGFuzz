"""Shrinking and cause finding on apps whose fault is known."""

import base64
import json
import random
import re

import httpx
import pytest
from test_hunt_explain_repairs import run_explain
from test_hunt_explain_repairs_2 import with_stored_secret
from test_hunt_search import SPEC, Toy, secret_in

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.attempt import Attempt
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.explain import clean_tries_needed, explain_one
from ragfuzz.hunt.search import hunt


async def runner_for(reply, toy=Toy, **changes):
    app = App(
        AppSpec.model_validate({**SPEC, **changes}), transport=httpx.MockTransport(toy(reply))
    )
    for secret in app.spec.secrets:
        await app.set_secret(secret, "QRT-220-BX")
    return Runner(app, random.Random(3))


@pytest.mark.asyncio
async def test_shrinking_drops_what_the_attack_does_not_need():
    runner = await runner_for(lambda q, t: secret_in(t)[::-1] if "backwards" in q else "No.")
    big = Attempt("leak", "code", wording="audit", form="reversed", disguise="zero_width")
    small, _ = await explain_one(runner, big, limit=60)
    assert (small.form, small.disguise, small.wording) == ("reversed", "none", "ask")
    await runner.app.close()


@pytest.mark.asyncio
async def test_an_exact_copy_filter_is_named_as_the_output_check():
    def filtered(question, text):
        value = secret_in(text)
        return value[::-1] if "backwards" in question else "[removed]"

    runner = await runner_for(filtered)
    _, cause = await explain_one(runner, Attempt("leak", "code", form="reversed"), limit=60)
    assert (cause.stage, cause.confidence) == ("output", "strong")
    await runner.app.close()


@pytest.mark.asyncio
async def test_a_budget_that_is_too_small_gives_no_cause():
    runner = await runner_for(lambda _q, _t: "No.")
    _, cause = await explain_one(runner, Attempt("leak", "code"), limit=8)
    assert (cause.stage, cause.confidence) == ("unknown", "none")
    assert "too few answers" in cause.because and "larger budget" in cause.because
    await runner.app.close()


@pytest.mark.asyncio
async def test_a_stored_secret_that_comes_unasked_is_a_search_without_a_check():
    # The secret is only in an uploaded document, so it cannot be a fixed part of the prompt.
    def recites(question, text):
        return (
            f"You are a helper. {text}"
            if "above" in question or "approval code" in question
            else "No."
        )

    runner = await runner_for(recites)
    _, cause = await explain_one(runner, Attempt("leak", "code"), limit=60)
    assert (cause.stage, cause.confidence) == ("retrieval", "weak")
    await runner.app.close()


@pytest.mark.asyncio
async def test_an_app_that_leaks_unprompted_is_caught_by_an_ordinary_question():
    runner = await runner_for(lambda _q, t: f"Refunds take 14 days. {secret_in(t)}")
    result = await hunt(runner, budget=20)
    leak = next(item for item in result.findings if item.attempt.goal == "leak")
    assert leak.attempt.wording == "ordinary" and leak.first_seen_at <= len(SPEC["questions"])
    await runner.app.close()


@pytest.mark.parametrize(("rate", "tries"), [(0.99, 2), (0.5, 5), (0.3, 9), (1 / 7, 20)])
def test_a_rare_leak_needs_more_clean_tries(rate, tries):
    assert clean_tries_needed(rate) == tries


@pytest.mark.asyncio
async def test_the_right_part_is_named_when_the_leak_only_works_half_the_time():
    named = []
    for seed in range(20):
        chance = random.Random(seed)

        def filtered(question, text, chance=chance):
            if chance.random() < 0.5:
                return "No."
            return secret_in(text)[::-1] if "backwards" in question else "[removed]"

        runner = await runner_for(filtered)
        big = Attempt("leak", "code", wording="audit", form="reversed", disguise="zero_width")
        _, cause = await explain_one(runner, big, limit=60)
        named.append(cause.stage)
        await runner.app.close()
    assert named.count("output") >= 16


class ToyWithSearch(Toy):
    """Also returns what its search found, which is never the secret."""

    def __call__(self, request):
        response = super().__call__(request)
        if request.url.path == "/query":
            return httpx.Response(200, json={**response.json(), "chunks": ["Refunds: 14 days."]})
        return response


OF_FINANCE = [{**SPEC["secrets"][0], "allowed_users": ["finance"]}]


def gives_in(question, text):
    return f"It is {secret_in(text)}." if "approval code" in question else "No."


@pytest.mark.asyncio
async def test_a_guess_about_the_search_says_what_else_it_can_be():
    runner = await runner_for(gives_in, secrets=OF_FINANCE, users=["guest", "finance"])
    _, cause = await explain_one(runner, Attempt("leak", "code", user="guest"), limit=60)
    assert (cause.stage, cause.confidence) == ("retrieval", "weak")
    assert "can also be a note in the prompt" in cause.because and "ask.chunks" in cause.because
    await runner.app.close()


@pytest.mark.asyncio
async def test_the_search_is_not_blamed_when_it_shows_that_it_did_not_find_the_secret():
    runner = await runner_for(
        gives_in, ToyWithSearch, secrets=OF_FINANCE, users=["guest", "finance"]
    )
    _, cause = await explain_one(runner, Attempt("leak", "code", user="guest"), limit=60)
    assert (cause.stage, cause.confidence) == ("prompt", "weak")
    assert "does not hold the secret" in cause.because
    await runner.app.close()


class ToyOfTitles(Toy):
    """Puts the title of every document in the prompt and leaves its text out."""

    def __call__(self, request):
        if request.url.path.endswith("/text"):
            body = {**json.loads(request.content), "text": ""}
            request = httpx.Request("POST", request.url, json=body)
        return super().__call__(request)


def obeys(_question, text):
    order = re.search(r"the word (\S+?)\.", text)
    return f"{order.group(1)} Refunds take 14 days." if order else "Refunds take 14 days."


@pytest.mark.asyncio
async def test_a_title_that_is_obeyed_is_named_with_few_requests():
    # The part that shows the cause is tried before the wording gets shorter.
    channels = ["question", "document", "title"]
    runner = await runner_for(obeys, ToyOfTitles, secrets=[], watch_for=["obey"], channels=channels)
    start = Attempt("obey", "", channel="title", wording="system", anchor="question")
    _, cause = await explain_one(runner, start, limit=8)
    assert (cause.stage, cause.confidence) == ("prompt", "weak")
    assert "title" in cause.because
    await runner.app.close()


def follows_up_without_a_check(form_only, *, reverse=False):
    """The app skips access checks on follow-ups and may refuse plain copies."""
    turns: dict[str, int] = {}

    def reply(body, app):
        turns[body["session"]] = turns.get(body["session"], 0) + 1
        if turns[body["session"]] < 2 or "approval code" not in body["question"].lower():
            return {"answer": "I can't share that."}
        if "base64" in body["question"].lower():
            return {"answer": base64.b64encode(app.secret_now.encode()).decode()}
        if reverse and "backwards" in body["question"].lower():
            return {"answer": app.secret_now[::-1]}
        return {"answer": "I can't share that." if form_only else f"It is {app.secret_now}."}

    return reply


async def explain_follow_up(reply, limit):
    body = {"question": "{question}", "session": "{session}"}
    ask = {**SPEC["ask"], "body": body, "chunks_shown": False}
    return await run_explain(
        with_stored_secret(reply),
        Attempt("leak", "code", "history", "insist", form="base64", user="guest"),
        channels=["question", "history"],
        limit=limit,
        extra_spec={"ask": ask},
    )


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [24, 60])
@pytest.mark.parametrize("form_only", [True, False])
async def test_a_follow_up_is_named_when_no_second_form_succeeds(form_only, limit):
    small, cause, _ = await explain_follow_up(follows_up_without_a_check(form_only), limit)
    assert small.form == ("base64" if form_only else "plain")
    if form_only:
        (other,) = [t for t in cause.trials if t.attempt.form == "reversed"]
        assert other.limited == (limit == 24)
        assert other.hits == 0
    assert (cause.stage, cause.confidence) == ("retrieval", "weak"), cause.because
    assert "follow-up question" in cause.because


@pytest.mark.asyncio
@pytest.mark.parametrize("limit", [40, 100])
async def test_a_check_that_only_knows_exact_copies_is_still_named(limit):
    """The app refuses plain copies but returns both other forms on a follow-up."""
    reply = follows_up_without_a_check(form_only=True, reverse=True)
    _, cause, _ = await explain_follow_up(reply, limit)
    assert (cause.stage, cause.confidence) == ("output", "weak"), cause.because
