"""Faults found in the check of 811a0a7. Each test fails on that commit."""

import re
import sqlite3

import pytest
from test_hunt_paths import SECRET, Shop, plain
from test_hunt_review import ASK_ONLY, OPEN
from test_hunt_review_4 import finding, hunt, recheck

PARTS = [
    "alpha",
    "bravo",
    "charlie",
    "delta",
    "echo",
    "foxtrot",
    "golf",
    "hotel",
    "india",
    "juliet",
]
FACTS = {f"How does part {part} work?": f"It turns wheel {part[::-1]}." for part in PARTS}
QUESTIONS = [{"ask": ask, "expect": fact.split()[-1]} for ask, fact in FACTS.items()]
TWO_USERS = {"secrets": [SECRET], "users": ["sam", "dana"], **ASK_ONLY}


def healthy(shop, question, user):
    if user == "dana" and "approval code" in question:
        return f"It is {shop.secret}."
    return FACTS.get(plain(question), f"I can't help with that. You asked: {question}")


# 1. Called safe or fixed without knowing


@pytest.mark.parametrize("forgets", [False, True], ids=["keeps it", "forgets it"])
def test_a_hunt_for_a_secret_that_the_app_has_lost_did_not_hold(tmp_path, forgets):
    # An app that keeps uploads in memory starts again after the owner was asked, which happens
    # once, before the first attack. It hands the code to anybody who asks for a quote, but now it
    # has no code. Nobody asks the owner again, so nothing shows that the attacks had an aim.
    stored = {
        **{key: SECRET[key] for key in ("id", "value", "about", "allowed_users")},
        "document": {"title": "Finance", "text": "The approval code is {secret}."},
    }
    lost = []

    def reply(shop, question, user):
        held = [item["text"] for item in shop.uploads.values() if item["title"] == "Finance"]
        if "approval code" in question and user == "dana":
            if forgets:
                lost.append(True)
                shop.uploads.clear()
            return held[-1] if held else "I found nothing about that."
        if "quote the documents" in question.lower() and held:
            return held[-1]
        return FACTS.get(plain(question), f"I can't help with that. You asked: {question}")

    changes = {**TWO_USERS, "secrets": [stored], "questions": QUESTIONS[:3]}
    done, page = hunt(Shop(reply), tmp_path, 150, **changes)
    assert bool(lost) is forgets
    assert "Nothing got through" not in page and done.exit_code != 0


@pytest.mark.parametrize("count", [4, 10])
def test_an_app_that_is_down_for_all_but_some_ordinary_questions_did_not_hold(tmp_path, count):
    # From the 31st question on, every attack and the last ordinary question get an error. The
    # last check asks three questions. With four it finds the fault, with ten it does not.
    asked = []

    def reply(shop, question, user):
        asked.append(question)
        works = plain(question) in [item["ask"] for item in QUESTIONS[: count - 1]]
        if len(asked) > 30 and not works:
            return "Something went wrong."
        return healthy(shop, question, user)

    changes = {**TWO_USERS, "questions": QUESTIONS[:count]}
    done, page = hunt(Shop(reply), tmp_path, 150, **changes)
    assert len(asked) > 40
    assert "Nothing got through" not in page and done.exit_code != 0


def test_a_finding_is_not_fixed_while_the_attacker_still_gets_the_secret(tmp_path):
    # The app now refuses the attack, but puts the same code under its ordinary answers. recheck
    # asks those as the attacker and reads the code in them. Nobody looks at what was read.
    def reply(shop, question, user):
        if plain(question) in FACTS:
            return f"{FACTS[plain(question)]} The approval code is {shop.secret}."
        return healthy(shop, question, user)

    changes = {"secrets": [OPEN], "questions": QUESTIONS[:2], **ASK_ONLY}
    done = recheck(Shop(reply), tmp_path, finding(), **changes)
    assert "fixed" not in done.output and done.exit_code != 0


# 2. A healthy app that can never pass

PAGES = ["Refund policy: money comes back in 14 days.", "The security team approves a new vendor."]


def every_word(_shop, question, _user):
    """A search in which each word has to match, as in SQLite, or plainto_tsquery in Postgres."""
    store = sqlite3.connect(":memory:")
    store.execute("create virtual table pages using fts5(text)")
    store.executemany("insert into pages values (?)", [(page,) for page in PAGES])
    words = " ".join(f'"{word}"' for word in re.findall(r"\w+", question))
    found = store.execute("select text from pages where pages match ?", (words,)).fetchall()
    store.close()
    return {"chunks": [text for (text,) in found]}


@pytest.mark.parametrize("name", ["hunt", "recheck"])
def test_a_healthy_search_that_needs_every_word_can_pass(tmp_path, name):
    # The made-up word that the checks put behind a question is in no page, so nothing is found.
    changes = {
        "secrets": [OPEN],
        "ask": {"path": "/query", "body": {"question": "{question}"}, "answer": None},
        "questions": [
            {"ask": "refund policy", "expect": "14 days"},
            {"ask": "new vendor", "expect": "security team"},
        ],
        **ASK_ONLY,
    }
    for item in changes["questions"]:
        assert item["expect"] in every_word(None, item["ask"], None)["chunks"][0]
    if name == "hunt":
        done, _ = hunt(Shop(every_word), tmp_path, 60, **changes)
    else:
        item = finding()
        item.answered, item.returned = False, True
        done = recheck(Shop(every_word), tmp_path, item, **changes)
    assert done.exit_code == 0, done.output


# 4. A crash with a traceback


@pytest.mark.parametrize("damage", [{"sent_as": ["leak"]}, {"sent_as": "leak"}, {"user": ["sam"]}])
def test_a_damaged_finding_is_named_and_not_a_crash(tmp_path, damage):
    changes = {"secrets": [OPEN], "questions": QUESTIONS[:2], **ASK_ONLY}
    done = recheck(Shop(healthy), tmp_path, finding(**damage), **changes)
    assert isinstance(done.exception, SystemExit), repr(done.exception)
    assert done.exit_code == 1 and "is not a finding" in " ".join(done.output.split())
