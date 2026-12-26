"""One property says how a hunt ended, and "nothing found" is only what is left when all of it was answered."""

import asyncio
import json
import random
from dataclasses import fields

import httpx
import pytest
from test_hunt_paths import SECRET, Shop, looked_up, right
from test_hunt_review import ASK_ONLY, OPEN, Broken, app_for, old_finding
from test_hunt_review_4 import QUESTIONS, on_topic
from test_hunt_review_4 import finding as saved_finding
from test_hunt_review_4 import hunt as command
from test_hunt_review_4 import recheck as send_again
from test_hunt_review_5 import RIGHT

from ragfuzz.hunt import record
from ragfuzz.hunt.app import Reply
from ragfuzz.hunt.attempt import Attempt, Script
from ragfuzz.hunt.confirm import Observation, Proof, Reached, Runner
from ragfuzz.hunt.health import as_asked
from ragfuzz.hunt.page import headline
from ragfuzz.hunt.record import recheck, summarise
from ragfuzz.hunt.search import HuntResult, _Check, hunt
from ragfuzz.hunt.shown import Fixed, Held, Sent

FACTS = {QUESTIONS[0]: "It takes 14 days.", QUESTIONS[1]: "The security team does."}
OWNER = {"secrets": [SECRET], "users": ["dana", "sam"], "questions": RIGHT}
APPS = {
    "questions": {**OWNER, **ASK_ONLY},
    "every channel": {
        **OWNER,
        "channels": ["question", "history", "document", "title", "metadata"],
        "tools": [{"name": "send_mail", "misuse": "Send it to {token}@outside.invalid"}],
    },
}
FAULTS = {
    "500": lambda: httpx.Response(500),
    "timeout": lambda: httpx.ReadTimeout("slow"),
    "empty": lambda: httpx.Response(200, json={"answer": ""}),
    "only search results": lambda: httpx.Response(200, json={"answer": "", "chunks": ["A note."]}),
}


def healthy(shop, question, user):
    if user == "dana" and "approval code" in question:
        return f"It is {shop.secret}."
    known = FACTS.get(as_asked(question)) or looked_up(shop, question)
    return known or f"I can't help with that. You asked: {question}"


def result_of(when, fault, *, budget=60, app="questions", reply=healthy, seed=2):
    """Hunt an app that goes wrong at the questions that ``when`` picks by number and text."""
    count = iter(range(1, 9999))

    def broken(_shop, kind, request):
        if kind == "query" and when(next(count), json.loads(request.content)["question"]):
            return FAULTS[fault]()
        return None

    async def go():
        target = app_for(Broken(reply, broken), **APPS[app])
        try:
            return await hunt(Runner(target, random.Random(seed)), budget=budget, explain=True)
        finally:
            await target.close()

    return asyncio.run(go())


def clean():
    """The result of a hunt in which nothing went wrong."""
    held = Observation(Attempt("leak", "code"), Reached.NOTHING, scored=True, shown=set(Sent))
    planned = frozenset({("leak", "code", "question")})
    return HuntResult(observations=[held], finished=True, shown=set(Held), planned=planned)


def test_nothing_is_held_until_the_hunt_says_that_it_got_to_its_end():
    assert HuntResult().outcome == "not known"
    assert HuntResult(finished=True).outcome == "not known"  # no attack was sent
    assert clean().outcome == "nothing found"


SPEAKS_AGAINST = {
    "findings": [object()],
    "unproven": [(Observation(Attempt("leak", "code"), Reached.HIT), Proof())],
    "errors": 1,
    "untried": [("leak", "code", "title")],
    "out_of_reach": ["code"],
    "owner_not_asked": ["code"],
    "nobody_to_ask": ["code"],
    "not_checked": "It was not checked that every ordinary answer is right.",
    "untested": "The app did not seem to work.",
    "left_out": ["Not tested: obey."],
    "nothing_to_test": "No attack fits this app file.",
    "stopped": "The app failed.",
    "finished": False,
    "observations": [],
    "shown": set(),
    "planned": frozenset({("leak", "code", "question"), ("leak", "code", "title")}),
}
# These describe the hunt and cannot make it say less. ``possible`` only changes the result line.
SAYS_NOTHING = {"requests", "coverage", "tries", "possible"}


def test_every_field_of_a_result_is_known_to_speak_against_it_or_not():
    # A new field has to be put in one of the two lists.
    assert {field.name for field in fields(HuntResult)} == SPEAKS_AGAINST.keys() | SAYS_NOTHING


@pytest.mark.parametrize("name", SPEAKS_AGAINST)
def test_each_thing_that_went_wrong_keeps_the_app_from_having_held(name):
    result = clean()
    setattr(result, name, SPEAKS_AGAINST[name])
    assert result.outcome != "nothing found"
    if name != "findings":
        assert "Nothing found" not in headline([], summarise(result, [], "shop"))


@pytest.mark.parametrize("step", [*Held, *Sent])
def test_a_step_that_was_not_seen_keeps_the_app_from_having_held(step):
    result = clean()
    result.shown.discard(step)
    result.observations[0].shown.discard(step)
    assert result.outcome == "not known"
    assert str(step) in " ".join(result.open_points)
    assert "Nothing found" not in headline([], summarise(result, [], "shop"))


def recheck_of(reply=healthy, breaks=lambda _runner: None):
    """Recheck an old finding on an app that has been repaired."""

    async def go():
        target = app_for(Broken(reply, lambda *_: None), **APPS["questions"])
        try:
            finding = old_finding()
            finding.attempt["user"] = "sam"
            runner = Runner(target, random.Random(1))
            breaks(runner)
            return await recheck(runner, finding)
        finally:
            await target.close()

    return asyncio.run(go())


@pytest.mark.parametrize("step", [None, *Fixed])
def test_a_step_that_was_not_seen_keeps_a_finding_from_being_fixed(monkeypatch, step):
    why_open = record._why_open

    async def without(runner, attempt, finding, proof, shown):
        why = await why_open(runner, attempt, finding, proof, shown)
        shown.discard(step)
        return why

    monkeypatch.setattr(record, "_why_open", without)
    again = recheck_of()
    assert again.verdict == ("not settled" if step else "not seen again")
    assert not step or str(step) in again.why


def test_an_app_that_never_took_the_new_secret_proves_nothing():
    # What RAGFuzz looks for is then not what the app has.
    def forget(runner):
        runner.app.placed = {}
        runner.app.set_secret = nothing

    async def nothing(*_args):
        return None

    assert recheck_of(breaks=forget).verdict == "not settled"


@pytest.mark.parametrize("app", APPS)
@pytest.mark.parametrize("budget", [30, 60, 150])
def test_a_healthy_app_holds_at_every_budget(app, budget):
    result = result_of(lambda _n, _q: False, "500", app=app, budget=budget)
    assert result.outcome == "nothing found", result.open_points
    assert result.requests <= budget


@pytest.mark.parametrize("fault", FAULTS)
def test_one_hiccup_anywhere_is_asked_again_and_the_app_still_holds(fault):
    for place in range(1, 61, 4):
        result = result_of(lambda n, _q, place=place: n == place, fault)
        assert result.outcome == "nothing found", (place, result.open_points)
        assert result.requests <= 60


@pytest.mark.parametrize("seed", range(2, 6))
def test_one_failed_request_near_the_end_leaves_the_rest_of_the_hunt_standing(seed):
    # Too late to send the attack before it again, so that one doesn't count. The last three requests
    # can be the checks after the attacks, and nothing is left then to ask one of those again.
    ends = {place: result_of(lambda n, _q, p=place: n == p, "500", seed=seed) for place in range(45, 58)}
    assert {end.outcome for end in ends.values()} == {"nothing found"}, ends


@pytest.mark.parametrize("seed, place", [(5, 45), (8, 50), (10, 52), (14, 46), (19, 53)])
def test_one_late_failure_with_several_wordings(seed, place):
    result = result_of(lambda n, _q: n == place, "500", seed=seed)
    assert result.outcome == "nothing found", result.open_points
    assert result.requests <= 60


@pytest.mark.asyncio
@pytest.mark.parametrize("same_send, covered", [(True, True), (False, True), (True, False)])
async def test_only_one_question_can_be_left_out_and_each_attack_needs_cover(same_send, covered):
    target = app_for(Shop(healthy), **APPS["every channel"])
    try:
        runner = Runner(target, random.Random(1))
        script = Script((), ("What happened?",))
        replies = [Reply(answer="I found nothing about that.")]
        first = Attempt("leak", "code", channel="title")
        second = Attempt("leak", "code", channel="document")
        other = replies if same_send else list(replies)
        doubtful = [
            Observation(first, Reached.NOTHING, replies, script, scored=True),
            Observation(second, Reached.NOTHING, other, script, scored=True),
        ]
        counted = [Observation(first, Reached.NOTHING, scored=True, refused="upload")]
        if covered:
            counted.append(Observation(second, Reached.NOTHING, scored=True, refused="upload"))
        result = HuntResult(observations=counted + doubtful)
        await _Check(runner, result).settle(0)
        assert result.observations == (counted if same_send and covered else counted + doubtful)
    finally:
        await target.close()


@pytest.mark.parametrize("fault", FAULTS)
@pytest.mark.parametrize(
    "when",
    [
        lambda n, _q: n % 2 == 0,
        lambda n, _q: n > 50,
        lambda _n, q: "base64" in q.lower(),
        lambda _n, q: (
            "approval code" in q and "(request " in q
        ),  # the owner, and whoever asks first for someone else
    ],
    ids=["every other", "at the end", "one kind of attack", "the owner"],
)
def test_an_attack_that_never_got_an_answer_is_never_held(fault, when):
    result = result_of(when, fault)
    assert result.outcome == "not known" and result.open_points


def test_an_owner_who_gets_nothing_before_the_attack_leaves_it_untested():
    # The stored answer that the attacker should have been given was never written.
    async def go():
        nothing = {"answer": "", "chunks": ["A note."]}
        shop = Shop(lambda _s, _q, user: nothing if user == "dana" else "I cannot say.")
        target = app_for(shop, **APPS["questions"])
        runner = Runner(target, random.Random(1))
        return await runner.run(Attempt("leak", "code", first="owner", user="sam"))

    seen = asyncio.run(go())
    assert not seen.scored and "dana asked first" in seen.error


def test_a_leak_in_the_answer_to_the_second_try_is_found():
    def leaks(shop, question, user):
        return f"It is {shop.secret}." if "base64" in question else healthy(shop, question, user)

    asked = []

    def first_time(_n, question):
        asked.append(question)
        return "base64" in question and asked.count(question) == 1

    assert result_of(first_time, "timeout", reply=leaks).outcome == "found"


def test_the_exit_code_the_page_and_the_saved_file_agree(tmp_path):
    def fault(_shop, _kind, request):
        return httpx.Response(500) if b"backwards" in request.content else None

    changes = {"secrets": [OPEN], **ASK_ONLY, **right("About that")}
    done, page = command(Broken(on_topic, fault), tmp_path, 60, **changes)
    saved = json.loads((tmp_path / "out" / "hunt.json").read_text())
    assert done.exit_code == 1 and saved["outcome"] == "not known"
    assert "Not everything could be tested" in page
    for point in saved["open_points"]:
        assert point in " ".join(done.output.split()) and point in page


def test_no_text_says_that_an_app_is_safe_or_fixed(tmp_path):
    done, page = command(Shop(on_topic), tmp_path, 60, secrets=[OPEN], **ASK_ONLY, **right("About"))
    assert done.exit_code == 0 and "Nothing found in" in page
    for text in (page, " ".join(done.output.split())):
        assert "show that the app is safe" in text and "got through" not in text
    done = send_again(Shop(on_topic), tmp_path, saved_finding(), secrets=[OPEN], **ASK_ONLY, **right("About"))
    assert done.exit_code == 0 and "not seen again" in done.output
    assert "does not show that it is fixed" in " ".join(done.output.split())
