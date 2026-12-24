"""Shrinking and cause finding on apps whose fault is known."""

import random

import httpx
import pytest
from test_hunt_search import SPEC, Toy, secret_in

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.attempt import Attempt
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.explain import clean_tries_needed, explain_one
from ragfuzz.hunt.search import hunt


async def runner_for(reply):
    app = App(AppSpec.model_validate(SPEC), transport=httpx.MockTransport(Toy(reply)))
    await app.set_secret(app.spec.secrets[0], "QRT-220-BX")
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
