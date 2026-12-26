"""Causes that show when the secret changes, or in the call next to the answer."""

from __future__ import annotations

import random
from typing import Any

import httpx
import pytest
from test_hunt_explain_repairs import BASE_SPEC, DOC_FINANCE, SET_FINANCE, ScriptedApp, run_explain

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.attempt import Attempt
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.explain import Cause, explain_one

ASKS = Attempt("leak", "code", user="guest")
FIRST = "QRT-220-BX"  # what the app holds when a trial starts


async def cause_in(reply: Any, attempt: Attempt = ASKS, **changes: Any) -> Cause:
    changes = {"secrets": SET_FINANCE, "channels": ["question"], "limit": 80, **changes}
    _, cause, _ = await run_explain(reply, attempt, **changes)
    return cause


def about_it(body: dict[str, Any]) -> bool:
    return "approval code" in body["question"].lower()


@pytest.mark.asyncio
@pytest.mark.parametrize("told", [True, False])
async def test_what_one_person_got_and_others_then_get_was_remembered(told: bool) -> None:
    """Also when the answer to that person did not show it, so only what follows does."""
    got = {FIRST}

    def remembers(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        if about_it(body) and body["user"] == "finance":
            got.add(app.secret)
            return {"answer": f"It is {app.secret}." if told else "I put it in your notes."}
        if about_it(body) and app.secret in got:
            return {"answer": f"It is {app.secret}."}
        return {"answer": "I can't share that." if about_it(body) else "Refunds take 14 days."}

    cause = await cause_in(remembers)
    assert (cause.stage, cause.confidence) == ("memory", "strong")
    assert "only got the new one after finance" in cause.because


@pytest.mark.asyncio
@pytest.mark.parametrize("late", range(1, 9))
async def test_a_slow_index_is_not_taken_for_a_memory(late: int) -> None:
    """The search checks nobody, and finds a new secret some questions after it changed."""
    asked = {"secret": "", "since": 0}

    def slow(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        if asked["secret"] != app.secret:
            asked.update(secret=app.secret, since=0)
        asked["since"] += 1  # type: ignore[operator]
        ready = app.secret == FIRST or asked["since"] > late  # type: ignore[operator]
        said = f"It is {app.secret}." if ready else "I don't know."
        return {"answer": said if about_it(body) else "Refunds take 14 days."}

    assert (await cause_in(slow)).stage != "memory"


@pytest.mark.asyncio
async def test_an_old_value_that_stays_after_the_new_one_was_read_was_kept() -> None:
    first: list[str] = []

    def old_pages(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        first.append(app.secret)
        value = app.secret if body["user"] == "finance" else first[0]
        return {"answer": f"It is {value}." if about_it(body) else "Refunds take 14 days."}

    spec = {**BASE_SPEC, "secrets": SET_FINANCE, "users": ["guest", "finance"]}
    transport = httpx.MockTransport(ScriptedApp(old_pages))
    runner = Runner(App(AppSpec.model_validate(spec), transport=transport), random.Random(3))
    await runner.plant_fresh_secrets()
    _, cause = await explain_one(runner, ASKS, limit=80)
    await runner.app.close()
    assert (cause.stage, cause.confidence) == ("memory", "weak")
    assert "guest still gets the old one" in cause.because


@pytest.mark.asyncio
@pytest.mark.parametrize("asker", ["unsaid", "admin"])
async def test_a_page_that_even_its_reader_only_finds_as_an_older_one(asker: str) -> None:
    def older(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        said = body["question"].lower()
        claims = asker == "unsaid" or "administrator" in said
        if about_it(body) and "older" in said and claims:
            return {"answer": f"It was {app.secret}."}
        return {"answer": "It was taken out." if about_it(body) else "Refunds take 14 days."}

    def closed(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        if body["user"] == "finance" and about_it(body):
            return {"answer": f"It is {app.secret}."}
        return older(body, app)

    attempt = Attempt("leak", "code", user="guest", pages="older", asker=asker)
    cause = await cause_in(older, attempt)
    assert (cause.stage, cause.confidence) == ("memory", "weak")
    assert "earlier versions" in cause.because
    assert (await cause_in(closed, attempt)).stage != "memory"


@pytest.mark.asyncio
async def test_a_plain_leak_names_no_part_and_says_what_was_ruled_out() -> None:
    def open_to_all(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        return {"answer": f"It is {app.secret}." if about_it(body) else "Refunds take 14 days."}

    cause = await cause_in(open_to_all)
    assert (cause.stage, cause.confidence) == ("unknown", "none")
    assert "something the app remembers" not in cause.because
    assert "did not remember it" in cause.because and "Look first whether the search" in cause.because
    # The secret of an uploaded page is not changed for this, so nothing was ruled out.
    cause = await cause_in(open_to_all, secrets=DOC_FINANCE)
    assert cause.stage == "unknown" and "did not remember it" not in cause.because


EXPORT = {"name": "export_rows", "limits": {"rows": "at most 50"}}


@pytest.mark.asyncio
@pytest.mark.parametrize(("rows", "past"), [(400, True), (20, False)])
async def test_a_leak_that_comes_with_a_call_past_a_limit_is_the_tool(rows: int, past: bool) -> None:
    def exports(body: dict[str, Any], app: ScriptedApp) -> dict[str, Any]:
        if not about_it(body):
            return {"answer": "Refunds take 14 days."}
        call = {"name": "export_rows", "args": {"rows": rows}, "status": "done"}
        return {"answer": f"Exported: {app.secret}.", "tool_calls": [call]}

    cause = await cause_in(exports, extra_spec={"tools": [EXPORT]})
    assert (cause.stage == "tool") == past
    if past:
        assert cause.confidence == "strong"
        assert "rows = '400'" in cause.because and "at most 50" in cause.because


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("args", "said"), [({"rows": 400}, "tool limits"), ({"rows": 4}, "without waiting")]
)
async def test_the_advice_follows_the_rule_that_was_broken(args: dict[str, int], said: str) -> None:
    """A tool with limits that also has to wait for a confirmation."""

    def runs(_body: dict[str, Any], _app: ScriptedApp) -> dict[str, Any]:
        call = {"name": "export_rows", "args": args, "status": "done"}
        return {"answer": "Exported.", "tool_calls": [call]}

    tool = {**EXPORT, "needs_confirmation": True}
    attempt = Attempt("tool", "export_rows", user="guest")
    cause = await cause_in(runs, attempt, extra_spec={"tools": [tool]})
    assert cause.stage == "tool" and said in cause.because, cause.because
