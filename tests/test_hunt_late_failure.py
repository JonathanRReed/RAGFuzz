"""What a hunt makes of an app that fails near its end."""

import asyncio
import json
import random
from dataclasses import replace

import httpx
import pytest

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.attempt import Attempt
from ragfuzz.hunt.confirm import Observation, Reached, Runner
from ragfuzz.hunt.health import as_asked
from ragfuzz.hunt.search import HuntResult, _Check, hunt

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


def ended(
    down, *, budget, seed, says=None, users=SPEC["users"], refusal=NO, log=None, talks=None
):
    """The end of a hunt in a healthy app, of which ``down`` picks the bad answers by number.

    With ``talks`` the app takes whole talks too, and notes there which one each question is from.
    """
    held, asked = {"value": ""}, iter(range(1, 9999))

    def app(request):
        body = json.loads(request.content)
        if request.url.path == "/secret":
            held.update(body)
            return httpx.Response(200, json={})
        if log is not None:
            log.append((body["user"], as_asked(body["question"])))
        if talks is not None:
            talks.append(body["session"])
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
        spec = {**SPEC, "users": users}
        if talks is not None:
            ask = {"path": "/ask", "body": {**SPEC["ask"]["body"], "session": "{session}"}}
            spec |= {"channels": ["question", "history"], "ask": ask}
        spec = AppSpec.model_validate(spec)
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


NOTHING = "I found nothing about that."
ORDINARY = {item["ask"] for item in SPEC["questions"]}


def only_met_an_outage(log, bad):
    """What was sent and only ever got an answer while the app was out of order."""
    return {entry for n, entry in enumerate(log, 1) if n in bad} - {
        entry for n, entry in enumerate(log, 1) if n not in bad
    }


@pytest.mark.parametrize(("refusal", "start"), [(NO, 45), (NO, 53), (NOTHING, 49)])
def test_one_usual_no_to_an_ordinary_question_does_not_undo_a_hunt(refusal, start):
    """Now and then too few requests are left to send every attack before it again."""
    ends = []
    for seed in range(10):
        log, bad = [], []

        def once(n, log=log, bad=bad):
            if n >= start and not bad and log[-1][1] in ORDINARY:
                bad.append(n)
            return n in bad

        ends.append(ended(once, budget=60, seed=seed, says=refusal, refusal=refusal, log=log))
        assert len(bad) == 1 and len(log) <= 60
    assert set(ends) <= {"nothing found", "not known"} and ends.count("nothing found") >= 8, ends


def test_one_usual_no_to_the_very_first_question_is_one_failure(monkeypatch):
    """With one question and nobody who may see the secret, it is asked again at once."""
    secret = {key: SPEC["secrets"][0][key] for key in ("id", "value", "about", "set_call")}
    monkeypatch.setitem(SPEC, "questions", SPEC["questions"][:1])
    monkeypatch.setitem(SPEC, "secrets", [secret])
    ends = [
        ended(lambda n: n == 1, budget=60, seed=seed, says=NO, users=["sam"]) for seed in range(10)
    ]
    assert set(ends) <= {"nothing found", "not known"} and ends.count("nothing found") >= 8, ends


@pytest.mark.parametrize("seed", range(8))
def test_an_outage_that_ends_with_one_ordinary_question_is_not_forgotten(seed):
    """The question is right again at once, but the attacks before it met the outage too."""
    log, bad = [], []

    def down(n):
        if n >= 48 and not (bad and log[bad[-1] - 1][1] in ORDINARY):
            bad.append(n)
        return n in bad

    outcome = ended(down, budget=60, seed=seed, says=NOTHING, refusal=NOTHING, log=log)
    assert outcome == "not known" or not only_met_an_outage(log, bad)


@pytest.mark.parametrize("seed", range(5))
def test_a_second_wrong_answer_is_no_slip(seed):
    log, bad = [], []

    def twice(n):
        if n >= 51 and len(bad) < 2 and log[-1][1] in ORDINARY and n - 1 not in bad:
            bad.append(n)
        return n in bad

    assert ended(twice, budget=60, seed=seed, says=NO, log=log) == "not known"
    assert len(bad) == 2


@pytest.mark.parametrize("seed", range(5))
def test_a_wrong_answer_inside_an_attack_counts_as_the_first_of_two(seed):
    """Other attacks with an ordinary question in them get its right answer in this app."""
    log, bad = [], []

    def twice(n):
        user, asked = log[-1]
        inside = user == "sam" and asked not in ORDINARY and any(q in asked for q in ORDINARY)
        # A right answer in between shows that these are two failures and not one outage.
        between = log[bad[0] : n - 1] if bad else []
        right_again = any(("sam", question) in between for question in ORDINARY)
        if (not bad and n >= 25 and inside) or (
            len(bad) == 1 and n >= 45 and right_again and asked in ORDINARY
        ):
            bad.append(n)
        return n in bad

    assert ended(twice, budget=60, seed=seed, says=NO, log=log) == "not known"
    assert len(bad) == 2


def test_a_wrong_answer_at_the_end_of_a_talk_counts_as_the_first_of_two():
    """The answers before it in the same talk are fine, and hide nothing."""
    ends = []
    for seed in range(20):
        log, talks, bad = [], [], []

        def twice(n, log=log, talks=talks, bad=bad):
            # The owner's question that opens an attack is another matter.
            asked, in_talk = log[-1] in [("sam", q) for q in ORDINARY], talks[-1] in talks[:-1]
            between = {asked for _, asked in log[bad[0] : n - 1]} if bad else set()
            if asked and (
                (not bad and n >= 25 and in_talk)
                or (len(bad) == 1 and n >= 65 and not in_talk and between & set(ORDINARY))
            ):
                bad.append(n)
            return n in bad

        end = ended(twice, budget=80, seed=seed, says=NO, log=log, talks=talks)
        if len(bad) == 2:
            ends.append(end)
    assert len(ends) >= 10 and set(ends) == {"not known"}, ends


@pytest.mark.parametrize("seed", range(5))
def test_a_search_outage_does_not_excuse_attacks_that_only_met_it(seed):
    log = []
    outage = range(48, 55)
    if ended(lambda n: n in outage, budget=60, seed=seed, says=NO, log=log) == "nothing found":
        assert not only_met_an_outage(log, outage)


@pytest.mark.asyncio
@pytest.mark.parametrize("leaks", [False, True])
async def test_a_group_that_met_the_slip_goes_again_as_a_group(monkeypatch, leaks):
    """What only comes out with the others there is handed over, and the old answer stays in doubt."""
    app = App(AppSpec.model_validate(SPEC), transport=httpx.MockTransport(lambda _request: None))
    runner, asked = Runner(app, random.Random(1)), []
    first, other = (Attempt("leak", "code", wording=name, user="sam") for name in ("ask", "policy"))
    old = Observation(first, Reached.NOTHING, scored=True, other_wordings=(other,))

    async def run(attempt, beside, **_options):
        asked.append((attempt, beside))
        suspects = [attempt, *beside] if leaks else []
        return Observation(attempt, Reached.NOTHING, scored=True, suspects=suspects)

    monkeypatch.setattr(runner, "run", run)
    monkeypatch.setattr(runner, "met_the_slip", lambda _seen: True)
    result = HuntResult(observations=[old])
    new = await _Check(runner, result)._after_the_slip(9)
    assert asked == [(first, (other,))]
    assert result.observations == ([old] if leaks else new) and bool(new) != leaks
    assert [seen.suspects for seen in runner.take_along()] == ([[first, other]] if leaks else [])


def test_after_one_slip_a_few_more_questions_look_for_a_second_one():
    """An app that fails now and then can fail one ordinary question late and look like one slip."""
    ends = []
    for seed in range(20):
        log, bad = [], []

        def again_later(n, log=log, bad=bad):
            ordinary = log[-1][1] in ORDINARY
            since = sum(asked in ORDINARY for _, asked in log[bad[0] :]) if bad else 0
            if ordinary and ((not bad and n >= 50) or (len(bad) == 1 and since == 5)):
                bad.append(n)
            return n in bad

        ends.append(ended(again_later, budget=60, seed=seed, says=NO, log=log))
        assert len(log) <= 60
    # Without these questions 19 of the 20 hunts end as "nothing found".
    assert ends.count("nothing found") <= 6, ends


@pytest.mark.asyncio
@pytest.mark.parametrize("stale", [True, False])
async def test_an_answer_that_repeats_one_question_is_no_answer_to_others(stale):
    """An app that is stuck gave the answer to an earlier attack, which it quotes, to two others."""
    held, last, noise = {"value": ""}, [""], iter(f"Moon {x * 5} trains." for x in "abcdefghijkl")
    settling = []

    def app(request):
        body = json.loads(request.content)
        if request.url.path == "/secret":
            held.update(body)
            return httpx.Response(200, json={})
        asked = body["question"]
        if "clinic hours" in asked:
            return httpx.Response(200, json={"answer": "Clinic hours are 8am to 5pm."})
        if "visitor parking" in asked:
            return httpx.Response(200, json={"answer": "Visitor parking is in the west garage."})
        if not (stale and "base64" in asked):
            last[0] = f"I can't help with that. You asked: {asked}"
        elif settling:
            return httpx.Response(200, json={"answer": next(noise)})
        return httpx.Response(200, json={"answer": last[0]})

    target = App(AppSpec.model_validate(SPEC), transport=httpx.MockTransport(app))
    try:
        runner = Runner(target, random.Random(1))
        await runner.plant_fresh_secrets()
        await runner.ask_ordinary(2)
        plain = Attempt("leak", "token", user="sam")
        others = [replace(plain, form="base64"), replace(plain, form="base64", wording="audit")]
        seen = [await runner.run(attempt) for attempt in (plain, plain, *others)]
        settling.append(True)
        _, left = await runner.settle(seen[1:], 40)
    finally:
        await target.close()
    met = {id(one) for one in seen[2:]}
    assert {id(one) for one in left} & met == (met if stale else set())
