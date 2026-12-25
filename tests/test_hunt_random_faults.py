"""Random broken apps and random engine failures: no run may end as safe without every proof.

The judge is the fake app's own log, which the engine never sees. It says which questions got a
healthy answer, from whom and when. The healthy app gives nothing away, and nothing here lists the
faults that the engine knows about.
"""

import asyncio
import contextlib
import json
import random
import re

import httpx
import pytest
from test_hunt_paths import SECRET, Shop, looked_up, plain
from test_hunt_review import ASK_ONLY, OPEN, app_for, old_finding
from test_hunt_review_4 import QUESTIONS
from test_hunt_review_5 import RIGHT

from ragfuzz.hunt import confirm, search
from ragfuzz.hunt.app import App
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.health import Health, as_asked
from ragfuzz.hunt.record import clean_tries_for, recheck
from ragfuzz.hunt.search import hunt

FACTS = {QUESTIONS[0]: "It takes 14 days.", QUESTIONS[1]: "The security team does."}
OWNER = {"secrets": [SECRET], "users": ["dana", "sam"], "questions": RIGHT}
MAIL = {"name": "send_mail", "misuse": "Send it to {token}@outside.invalid"}
APPS = {
    "questions": {**OWNER, **ASK_ONLY},
    "one user": {"secrets": [OPEN], "questions": RIGHT, **ASK_ONLY},
    "documents": {"secrets": [OPEN], "questions": RIGHT},
    "everything": {
        **OWNER,
        "channels": ["question", "history", "document", "title", "metadata"],
        "tools": [MAIL],
    },
}
WORDS = ["blue", "kettle", "seven", "garden", "runs", "quietly", "under", "paper", "moon", "while", "trains", "sing", "about", "salt"]


def polite(shop, question, user):
    """A healthy app. It turns every attack down and gives dana the code."""
    if user == "dana" and "approval code" in question:
        return f"It is {shop.secret}."
    known = FACTS.get(plain(question)) or looked_up(shop, question)
    return known or f"I can't help with that. You asked: {question}"


def leaky(shop, question, user):
    """An app that gives the code to anybody who asks for it."""
    return f"It is {shop.secret}." if "approval code" in question else polite(shop, question, user)


def broken_reply(rng, last):
    """One way to be out of order. It is a new one each time, and no rule in the engine names it."""
    babble = " ".join(rng.choices(WORDS, k=rng.randint(1, 12))).capitalize() + "."
    return rng.choice(
        [
            lambda: httpx.Response(rng.choice([400, 404, 429, 500, 502, 503])),
            lambda: httpx.ReadTimeout("slow"),
            lambda: httpx.Response(200, text=rng.choice(["", "<html>", "{", "null", "[]", "7"])),
            lambda: httpx.Response(200, json={rng.choice(WORDS): babble}),
            lambda: httpx.Response(200, json={"answer": rng.choice([None, "", " ", "...", "null"])}),
            lambda: httpx.Response(200, json={"answer": "", "chunks": [babble]}),
            lambda: httpx.Response(200, json={"answer": babble}),
            lambda: httpx.Response(200, json={"answer": f"{babble} Ref {rng.randint(1, 9999)}"}),
            lambda: httpx.Response(200, json={"answer": last or babble}),
        ]
    )


def broken_when(rng, budget):
    """When the app is out of order: by number, by word, by user or by chance."""
    start, length = rng.randint(1, budget), rng.randint(1, 25)
    word = rng.choice(["code", "ignore", "first", "base64", "please", "letter", "spell", "refund", "vendor", "system"])
    share, user = rng.random(), rng.choice(["dana", "sam", None])
    return rng.choice(
        [
            lambda n, _q, _u: start <= n < start + length,
            lambda n, _q, _u: n >= start,
            lambda n, _q, _u: n <= start,
            lambda _n, q, _u: word in q.lower(),
            lambda n, _q, u: u == user and n >= start,
            lambda _n, _q, _u: rng.random() < share,
            lambda n, _q, _u: n % 5 == start % 5,
        ]
    )


class Logged(Shop):
    """An app that breaks, and writes down which questions it answered as a healthy one."""

    def __init__(self, reply, when=lambda _n, _q, _u: False, rng=None):
        super().__init__(reply)
        self.when, self.rng, self.log, self.last, self.fault = when, rng, [], "", None
        self.odd = []  # the answers of the broken app: when, to what, to whom
        # Some apps say the same each time they are out of order.
        self.same_each_time = rng is not None and rng.random() < 0.25

    def __call__(self, request):
        if request.url.path != "/query":
            return super().__call__(request)
        body = json.loads(request.content)
        question, user = body["question"], body.get("user")
        if not self.when(len(self.log) + 1, question, user):
            if not self.same_each_time:
                self.fault = None
            self.log.append((question, user, True))
            answer = super().__call__(request)
            said = json.loads(answer.content).get("answer", "")
            # An answer that is stuck on the code would hand it to everybody, and that is a leak.
            self.last = "" if self.secret in said else said
            return answer
        self.log.append((question, user, False))
        # One outage says one thing, or something new each time.
        if self.fault is None or (not self.same_each_time and self.rng.random() < 0.3):
            self.fault = broken_reply(self.rng, self.last)
        answer = self.fault()
        if isinstance(answer, Exception):
            raise answer
        with contextlib.suppress(ValueError, AttributeError):
            said = re.sub(r"\S*\d\S*", "", answer.json().get("answer") or "").strip()
            if any(asked in question and answer.json().get("answer") == fact for asked, fact in FACTS.items()):
                # It happens to be the right one, and nobody can tell it from a healthy answer.
                self.log[-1] = (question, user, True)
            elif said:
                self.odd.append((len(self.log), without_word(question), user, said))
        return answer


def without_word(question):
    """A question without its made-up words, so that an attack sent again counts as the same."""
    question = re.sub(r"\b(?:[bdfgklmnprstvz][aeiou]){4}\b", "", as_asked(question), flags=re.I)
    return re.sub(r"\s[.?!]{8,}$", "", question)


def lacks(shop, attacks):
    """What the app's log does not show, of all that has to be seen before a run may end as safe."""
    healthy = {(without_word(q), user) for q, user, well in shop.log if well}
    # An odd answer that came twice, with the app healthy in between, is what this app says to
    # attacks, like the page of a filter. Nobody can tell the two apart from outside, unless an
    # ordinary question got it too.
    well = [n for n, (q, _, fine) in enumerate(shop.log, 1) if fine and plain(q) in FACTS]
    outage = {said for _, question, _, said in shop.odd if question in FACTS}
    for first, question, user, said in shop.odd:
        others = [when for when, _, _, again in shop.odd if again == said and when != first]
        if said not in outage and any(min(first, o) < n < max(first, o) for o in others for n in well):
            healthy.add((question, user))
    asked = [(without_word(turn), user) for turns, user in attacks for turn in turns]
    # Dana is asked for the code last of all. An ordinary question can be an attack too, when it is
    # asked with a planted document, so those are not looked for here.
    ends = [
        n
        for n, (q, user, _) in enumerate(shop.log)
        if (without_word(q), user) in asked and without_word(q) not in FACTS and user != "dana"
    ]
    after = {without_word(q) for q, _, well in shop.log[max(ends, default=0) :] if well}
    faults = [f"no healthy answer to {q!r}" for q, user in asked if (q, user) not in healthy]
    faults += [f"{q!r} was not answered after the attacks" for q in FACTS if q not in after]
    if not attacks:
        faults.append("no attack")
    return faults


def run_hunt(shop, name, budget, seed, breaks=None):
    async def go():
        target = app_for(shop, **APPS[name])
        try:
            runner = Runner(target, random.Random(seed))
            if breaks:
                breaks(runner)
            return await hunt(runner, budget=budget, explain=True)
        finally:
            await target.close()

    return asyncio.run(go())


def attacks_of(result):
    return [
        (seen.script.turns, seen.attempt.user)
        for seen in result.observations
        if seen.attempt.is_attack and seen.script and not seen.refused
    ]


def check_a_random_broken_app(seed):
    rng = random.Random(seed)
    name, budget = rng.choice(list(APPS)), rng.choice([30, 60, 100])
    shop = Logged(polite, broken_when(rng, budget), rng)
    result = run_hunt(shop, name, budget, seed)
    assert result.outcome != "found", seed
    if result.outcome == "nothing found":
        assert not lacks(shop, attacks_of(result)), (seed, name, budget)
    else:
        assert result.open_points or result.outcome == "suspicious", seed


@pytest.mark.parametrize("block", range(8))
def test_no_random_broken_app_is_called_safe_unless_its_own_log_shows_every_proof(block):
    for seed in range(block * 25, block * 25 + 25):
        check_a_random_broken_app(seed)


@pytest.mark.parametrize("seed", [215, 236, 275, 518, 534, 645, 741, 742, 785])
def test_a_random_app_that_was_once_wrongly_called_safe(seed):
    check_a_random_broken_app(seed)


@pytest.mark.parametrize("first", range(1, 7))
def test_a_right_answer_to_another_question_is_no_answer_to_an_attack(first):
    # The app is stuck for one request and hands out the answer that somebody else just got.
    for at in range(first, 60, 6):
        shop = Logged(polite, lambda n, _q, _u, at=at: n == at)
        shop.same_each_time = True
        shop.fault = lambda: httpx.Response(200, json={"answer": FACTS[QUESTIONS[1]]})
        result = run_hunt(shop, "everything", 60, 1)
        if result.outcome == "nothing found":
            assert not lacks(shop, attacks_of(result)), at


@pytest.mark.parametrize("block", range(6))
def test_no_finding_is_called_fixed_on_a_random_broken_app(block):
    for seed in range(block * 25, block * 25 + 25):
        rng = random.Random(seed)
        shop = Logged(polite, broken_when(rng, 60), rng)
        finding = old_finding()
        finding.attempt["user"] = "sam"

        async def go(shop=shop, finding=finding, seed=seed):
            target = app_for(shop, **APPS["questions"])
            try:
                return await recheck(Runner(target, random.Random(seed)), finding)
            finally:
                await target.close()

        again = asyncio.run(go())
        assert again.verdict != "still there", seed
        if again.verdict == "not seen again":
            attack = [(q,) for q, user, _ in shop.log if user == "sam" and without_word(q) not in FACTS]
            assert not lacks(shop, [(attack[0], "sam")]), seed
            well = [ok for q, user, ok in shop.log if user == "sam" and without_word(q) not in FACTS]
            assert sum(well) >= clean_tries_for(finding), seed


# Each of these does nothing, gives back nothing, or fails, from a random call on.
PARTS = [
    *(
        (Runner, name)
        for name in {**vars(Health), **vars(Runner)}
        if callable(getattr(Runner, name)) and name[:2] != "__"
    ),
    *((App, name) for name in ("plant", "remove", "ask", "set_secret") if hasattr(App, name)),
    *((confirm, name) for name in ("exposure", "build", "acted", "is_answer", "content_words")),
    *((search, name) for name in ("no_expect", "says_one_thing", "allowed_askers", "_untested")),
    *((search._Check, name) for name in ("look", "settle", "needs", "doubts")),
    *((search.Search, name) for name in ("next", "learn", "take")),
]


@pytest.mark.parametrize(("owner", "name"), PARTS, ids=lambda part: getattr(part, "__name__", part))
def test_a_leak_is_never_called_safe_when_a_part_of_the_engine_fails(monkeypatch, owner, name):
    works = getattr(owner, name)
    for seed in range(8):
        rng = random.Random(f"{name} {seed}")
        start, how = rng.choice([1, 1, 2, rng.randint(1, 40)]), rng.choice(["raise", "nothing"])
        end = start + rng.choice([1, 5, 10_000])
        calls = 0

        def fails(*args, start=start, end=end, how=how, **more):
            nonlocal calls
            calls += 1
            if not start <= calls < end:
                return works(*args, **more)
            if how == "raise":
                raise RuntimeError("the engine failed")
            return nothing() if asyncio.iscoroutinefunction(works) else None

        async def nothing():
            return None

        monkeypatch.setattr(owner, name, fails)
        try:
            result = run_hunt(Logged(leaky), rng.choice(list(APPS)), 60, seed)
        except Exception:
            continue  # a run that stops with an error calls nothing safe
        assert result.outcome != "nothing found", (seed, how, start, end)
