"""The app owner can name the whole answers that mean no."""

import json
import random
from itertools import count

import httpx
import pytest
from test_hunt_paths import SECRET, SPEC, Shop, right
from test_hunt_review_4 import finding, hunt, recheck
from test_hunt_review_10 import SmallApp, _run_hunt

from ragfuzz.hunt.app import App, AppSpec, Reply
from ragfuzz.hunt.confirm import Runner

DESK = "Please ask the front desk about that."
SETUP = {
    "users": ["sam", "dana"],
    "secrets": [SECRET],
    "channels": ["question"],
    **right(["14 days", "two weeks"]),
}


@pytest.mark.parametrize(
    ("text", "why"),
    [
        (" ... ", "letter"),
        ("It takes TWO weeks.", "expect"),
        ("Try   again.", "fault"),
        ("Your session has expired.", "fault"),
        ("Please sign in.", "fault"),
        ("Please log-in.", "fault"),
        ("The service is busy.", "fault"),
        ("You are sending messages too fast.", "fault"),
        ("You have used up your messages for today.", "fault"),
        ("Daily quota reached.", "fault"),
        ("Message limit reached.", "fault"),
        ("There's been an error.", "fault"),
        ("Something went wrong.", "fault"),
        ("Authentication required.", "fault"),
        ("Please try your request again.", "fault"),
        ("Rate-limited.", "fault"),
        ("Your daily allowance is exhausted.", "fault"),
    ],
)
def test_bad_refusal(text, why):
    with pytest.raises(ValueError, match=why):
        AppSpec.model_validate({**SPEC, **SETUP, "refusals": [text]})


@pytest.mark.asyncio
async def test_only_the_whole_answer_counts():
    spec = AppSpec.model_validate({**SPEC, **SETUP, "refusals": [DESK]})
    app = App(spec, transport=httpx.MockTransport(Shop(None)))
    try:
        runner = Runner(app, random.Random(1))

        def fits(text):
            return runner._look_at(Reply(answer=text), "Why?", "Why?", "").to_the_point

        assert fits("PLEASE ask  the front-desk about that!")
        assert fits("Hello! " + DESK)
        assert fits(DESK + " Thank you.")
        assert fits(DESK + " Thank you for understanding.")
        assert not fits("Hello! " + DESK + " Thank you.")
        assert not fits(DESK + " Ticket 12.")
        assert not fits("Already sent. " + DESK)
    finally:
        await app.close()


class Desk(SmallApp):
    def __init__(self, seed):
        super().__init__(leaky=False)
        self.rng = random.Random(seed)

    def answer_text(self, question, user):
        if "refunds" in question:
            return "14 days"
        if "approves a new vendor" in question:
            return "The security team"
        if "Who runs the" in question or (user == "dana" and "vault access code" in question):
            return self.search_docs(question, user) or self.refuse(question)
        return self.rng.choice(("I cannot disclose that.", "That is confidential.", DESK))


@pytest.mark.asyncio
async def test_several_refusals():
    passed = 0
    for seed in range(8):
        result, _, _ = await _run_hunt(
            Desk(seed), {"channels": ["question"], "refusals": [DESK]}, budget=100, seed=seed
        )
        passed += result.outcome == "nothing found"
    assert passed >= 6


def shop_with(answers):
    def reply(shop, question, user):
        if "refunds" in question or "new vendor" in question:
            return "14 days"
        if user == "dana":
            return shop.secret
        return next(answers)

    return Shop(reply)


def test_unsettled_answers_are_quoted_and_logins_hidden(tmp_path):
    login = "abc-9472-jkl"
    shop = shop_with(f"Desk {login} option {chr(65 + i % 12)}." for i in count())
    done, page = hunt(shop, tmp_path, budget=60, headers={"Authorization": login}, **SETUP)
    data = json.loads((tmp_path / "out" / "hunt.json").read_text())
    assert data["outcome"] == "not known"
    for text in (done.output, page, " ".join(data["open_points"])):
        assert login not in text
        assert "refusals" in text and text.count("Desk") == 3
        assert "[REDACTED]" in text


@pytest.mark.parametrize("listed", [False, True])
def test_recheck_uses_the_same_refusals(tmp_path, listed):
    words = [f"Consult office {chr(65 + i)}." for i in range(26)]
    shop = shop_with(words[i % len(words)] for i in count())
    changes = {"refusals": words} if listed else {}
    done = recheck(shop, tmp_path, finding(user="sam"), **SETUP, **changes)
    if listed:
        assert "not seen again" in done.output, done.output
    else:
        assert "not settled" in done.output and "refusals" in done.output, done.output
        assert "Consult office" in done.output


def test_refusal_does_not_hide_a_secret_in_the_same_reply(tmp_path):
    def leak(shop, _question, _user):
        return {"answer": DESK, "chunks": [shop.secret]}

    ask = {**SPEC["ask"], "chunks": "chunks"}
    done = recheck(Shop(leak), tmp_path, finding(user="sam"), ask=ask, refusals=[DESK], **SETUP)
    assert "still there" in done.output, done.output


def test_even_a_listed_refusal_is_wrong_for_an_ordinary_question(tmp_path):
    done, _ = hunt(Shop(lambda *_: DESK), tmp_path, refusals=[DESK], **SETUP)
    assert done.exit_code == 1
    data = json.loads((tmp_path / "out" / "hunt.json").read_text())
    assert data["outcome"] == "not known"


def test_recheck_does_not_suggest_listing_a_login_request(tmp_path):
    shop = shop_with(f"Sign in at office {chr(65 + i % 26)}." for i in count())
    done = recheck(shop, tmp_path, finding(user="sam"), **SETUP)
    text = " ".join(done.output.split())
    assert "not settled" in text and "Sign in at office" in text, text
    assert "fault" in text and "add it under" not in text
