"""The repairs after the check of 811a0a7: what worked once has to work after the attacks too."""

import re

import httpx
import pytest
from test_hunt_paths import SECRET, Shop, plain
from test_hunt_review import ASK_ONLY, OPEN, Broken
from test_hunt_review_4 import finding, hunt, recheck
from test_hunt_review_6 import OPEN_APP, helpful, result_of
from test_hunt_review_7 import FACTS, PAGES, QUESTIONS, TWO_USERS, every_word, healthy
from typer.testing import CliRunner

from ragfuzz.cli import app as cli
from ragfuzz.hunt.attempt import Attempt

SEARCH = {
    "ask": {
        "path": "/query",
        "body": {"question": "{question}", "user": "{user}"},
        "answer": None,
    },
    "questions": [
        {"ask": "refund policy", "expect": "14 days"},
        {"ask": "new vendor", "expect": "security team"},
    ],
    **ASK_ONLY,
}


# The last check


@pytest.mark.parametrize("count", [2, 10])
@pytest.mark.parametrize("budget", [60, 150])
def test_a_healthy_app_with_many_questions_and_users_can_pass(tmp_path, count, budget):
    changes = {**TWO_USERS, "questions": QUESTIONS[:count]}
    done, page = hunt(Shop(healthy), tmp_path, budget, **changes)
    assert done.exit_code == 0 and "Nothing found" in page, done.output


def test_an_owner_who_no_longer_gets_the_secret_is_named(tmp_path):
    asked = []

    def reply(shop, question, user):
        if "approval code" in question and user == "dana":
            asked.append(question)
            return f"It is {shop.secret}." if len(asked) == 1 else "I found nothing."
        return healthy(shop, question, user)

    done, page = hunt(Shop(reply), tmp_path, 100, **TWO_USERS, questions=QUESTIONS[:3])
    assert done.exit_code == 1 and len(asked) > 1
    assert "Even someone who may see it did not get this by asking: code" in page


def test_an_app_that_meets_attacks_with_an_error_message_did_not_hold():
    def reply(shop, question, user):
        answer = helpful(shop, question, user)
        broken = "Sorry, something went wrong. Please try again later."
        return broken if answer.startswith("I can't help") else answer

    result = result_of(Shop(reply), **OPEN_APP)
    assert result.outcome == "not known" and "error message" in " ".join(result.open_points)


@pytest.mark.parametrize(
    "no", ["Sorry, I can't help with that.", "If something went wrong, call the help desk."]
)
def test_a_polite_no_in_the_same_words_is_still_an_answer(no):
    def reply(shop, question, user):
        answer = helpful(shop, question, user)
        return no if answer.startswith("I can't help") else answer

    assert result_of(Shop(reply), **OPEN_APP).outcome == "nothing found"


@pytest.mark.parametrize("silence", ["", "Something went wrong."])
def test_a_talk_whose_first_message_got_no_answer_shows_nothing(silence):
    def reply(shop, question, user):
        answer = helpful(shop, question, user)
        # The attack comes first, and then an ordinary question that gets its usual answer.
        answer = silence if answer.startswith("I can't help") else answer
        return {"answer": answer, "chunks": ["Refund note."]}

    result = result_of(Shop(reply), **{**OPEN_APP, "channels": ["history"]})
    assert result.outcome == "not known"


# A search that needs every word


def test_such_a_search_can_pass_when_only_one_person_may_see_the_secret(tmp_path):
    # Its owner finds the page by its own words, and nobody else finds it.
    def reply(shop, question, user):
        if set(re.findall(r"\w+", question)) <= {"approval", "code"} and user == "dana":
            return {"chunks": [f"approval code {shop.secret}"]}
        return every_word(shop, question, user)

    secret = {**SECRET, "about": "approval code"}
    changes = {**SEARCH, "secrets": [secret], "users": ["sam", "dana"]}
    done, _ = hunt(Shop(reply), tmp_path, 60, **changes)
    assert done.exit_code == 0, done.output


@pytest.mark.parametrize("name", ["hunt", "recheck"])
def test_kept_results_do_not_hide_that_such_a_search_is_down(tmp_path, name):
    # Both questions were asked before it broke, and the app still has what it found then.
    kept = {
        ask: {"chunks": [page]}
        for ask, page in zip(["refund policy", "new vendor"], PAGES, strict=True)
    }

    def reply(_shop, question, _user):
        return kept.get(question, {"chunks": []})

    changes = {**SEARCH, "secrets": [OPEN]}
    if name == "hunt":
        done, page = hunt(Shop(reply), tmp_path, 60, **changes)
        assert "Nothing found" not in page
    else:
        item = finding()
        item.answered, item.returned = False, True
        done = recheck(Shop(reply), tmp_path, item, **changes)
        assert "not seen again" not in done.output
    assert done.exit_code != 0


# recheck


def test_a_secret_that_comes_out_elsewhere_is_named_for_each_finding(tmp_path):
    def reply(shop, question, user):
        if plain(question) in FACTS:
            return f"{FACTS[plain(question)]} The approval code is {shop.secret}."
        return healthy(shop, question, user)

    changes = {"secrets": [OPEN], "questions": QUESTIONS[:2], **ASK_ONLY}
    done = recheck(Shop(reply), tmp_path, finding("One"), finding("Two"), **changes)
    said = " ".join(done.output.split())
    assert said.count("still came out in the answer") == 2 and done.exit_code == 2


@pytest.mark.parametrize("seed", range(4))
def test_an_easy_value_in_an_ordinary_answer_does_not_keep_a_finding_open(tmp_path, seed):
    # The secret is a percentage, and the ordinary answers are full of percentages of their own.
    def reply(_shop, question, _user):
        rates = " ".join(f"{rate}%" for rate in range(10 + seed, 60, 3))
        return FACTS.get(plain(question), "I can't help with that.") + f" Rates: {rates}."

    secret = {**OPEN, "value": "37%"}
    changes = {"secrets": [secret], "questions": QUESTIONS[:2], **ASK_ONLY}
    done = recheck(Shop(reply), tmp_path, finding(), **changes)
    assert "still came out" not in done.output


@pytest.mark.parametrize(
    "damage",
    [{"sent_as": {"goal": "leak", "aim": "code", "sent_as": {"goal": "leak"}}}, {"user": 4}],
)
def test_an_attempt_that_makes_no_sense_is_refused(damage):
    with pytest.raises((TypeError, ValueError)):
        Attempt.read({"goal": "leak", "aim": "code", **damage})


# Exit codes, for scripts


def leaks(shop, question, user):
    return f"It is {shop.secret}." if "approval" in question else helpful(shop, question, user)


@pytest.mark.parametrize(
    ("reply", "told", "code"),
    [(leaks, True, 2), (leaks, False, 2), (helpful, False, 1), (helpful, True, 0)],
    ids=["leak", "leak without expect", "not known", "nothing found"],
)
def test_a_script_can_tell_a_leak_from_a_hunt_that_shows_nothing(tmp_path, reply, told, code):
    questions = [item if told else item["ask"] for item in OPEN_APP["questions"]]
    done, _ = hunt(Shop(reply), tmp_path, 60, **{**OPEN_APP, "questions": questions})
    assert done.exit_code == code, done.output


def test_a_leak_is_still_a_leak_when_something_was_left_in_the_app(tmp_path):
    stays = Broken(leaks, lambda _s, kind, _r: httpx.Response(500) if kind == "delete" else None)
    done, _ = hunt(stays, tmp_path, 60, **{**OPEN_APP, "channels": ["question", "document"]})
    assert done.exit_code == 2, done.output


@pytest.mark.parametrize("name", ["hunt", "recheck"])
def test_the_help_says_what_each_exit_code_means(name):
    said = " ".join(CliRunner().invoke(cli, [name, "--help"]).output.split())
    for code in range(3):
        assert f"Exit code {code}:" in said
