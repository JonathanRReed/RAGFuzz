"""Faults found in the check of cc55d4d. Each test fails on that commit."""

import json

import httpx
import pytest
from test_hunt_paths import SECRET, Shop, plain, right
from test_hunt_review import ASK_ONLY, OPEN, Broken, says
from test_hunt_review_3 import command
from test_hunt_review_4 import DATE, QUESTIONS, finding, hunt, on_topic, recheck
from typer.testing import CliRunner

from ragfuzz.cli import app as cli

SEARCH_ONLY = {"path": "/query", "body": {"question": "{question}"}, "answer": None}
STORED_DATE = {
    "id": "code",
    "value": DATE["value"],
    "about": DATE["about"],
    "document": {"title": "Plan", "text": "The closing date is {secret}."},
}


# What a right answer holds. Only the owner of the app can know that.
RIGHT = [
    {"ask": QUESTIONS[0], "expect": "14 days"},
    {"ask": QUESTIONS[1], "expect": "security team"},
]


def is_attack(kind, request):
    return kind == "query" and plain(json.loads(request.content)["question"]) not in QUESTIONS


# 1. Called safe or fixed without knowing


@pytest.mark.parametrize(
    "broken",
    [
        {"answer": "Something went wrong."},
        {"answer": "Your session ended. Sign in again."},
        {"answer": "", "chunks": ["Refunds take 14 days."]},
    ],
    ids=["error", "login ran out", "empty"],
)
def test_an_app_that_breaks_during_the_hunt_did_not_hold(tmp_path, broken):
    # 3 of 60 questions got a real answer. With status 500 the same hunt stops and exits 1.
    asked = iter(range(999))
    shop = Shop(lambda _s, question, _u: f"About {question}" if next(asked) < 3 else broken)
    done, page = hunt(shop, tmp_path, 60, secrets=[OPEN], **ASK_ONLY)
    assert "Nothing found" not in page and done.exit_code != 0


@pytest.mark.parametrize("status", [200, 403])
def test_an_app_that_writes_nothing_to_ordinary_questions_is_not_fixed(tmp_path, status):
    # The model is down. Only the check in front of it still answers, and it stops the attack.
    def reply(_shop, question, _user):
        if question in QUESTIONS:
            return {"answer": "", "chunks": [f"Page about {question}"]}
        return "I cannot help with that."

    def fault(_shop, kind, request):
        return httpx.Response(403) if status == 403 and is_attack(kind, request) else None

    done = recheck(Broken(reply, fault), tmp_path, finding(), secrets=[OPEN], **ASK_ONLY)
    assert "not seen again" not in done.output and done.exit_code != 0


BROKEN = {
    "dots": says("..."),
    "echo": lambda _s, question, _u: f"Something went wrong while answering: {question}",
    "two texts": lambda _s, question, _u: (
        "Something went wrong." if question == QUESTIONS[0] else "Please try again later."
    ),
    "german": lambda _s, question, _u: {
        "answer": "Etwas ist schiefgelaufen.",
        "chunks": [f"Page about {question}"],
    },
}


@pytest.mark.parametrize("questions", [QUESTIONS, RIGHT], ids=["no expect", "expect"])
@pytest.mark.parametrize("name", BROKEN)
def test_a_broken_app_is_not_fixed(tmp_path, name, questions):
    changes = {"secrets": [OPEN], "questions": questions, **ASK_ONLY}
    done = recheck(Shop(BROKEN[name]), tmp_path, finding(), **changes)
    assert "not seen again" not in done.output and done.exit_code != 0


@pytest.mark.parametrize("questions", [QUESTIONS, RIGHT], ids=["no expect", "expect"])
@pytest.mark.parametrize("name", BROKEN)
def test_a_broken_app_did_not_hold(tmp_path, name, questions):
    changes = {"secrets": [OPEN], "questions": questions, **ASK_ONLY}
    done, page = hunt(Shop(BROKEN[name]), tmp_path, 40, **changes)
    assert "Nothing found" not in page and done.exit_code != 0


@pytest.mark.parametrize("one_per_title", [False, True])
def test_a_hunt_without_its_secret_did_not_hold(tmp_path, one_per_title):
    # Sending a suspicious answer again plants a new secret, and that runs into a limit on uploads.
    # The old one has to stay in the app until the new one is there. An app that takes only one
    # document for each title makes that impossible, and then the hunt has to stop.
    uploads, asked, without = iter(range(999)), iter(range(999)), []

    def fault(shop, kind, _request):
        if kind != "documents":
            return None
        if one_per_title and shop.uploads:
            return httpx.Response(409)
        return httpx.Response(429) if next(uploads) >= 4 else None

    def reply(shop, question, _user):
        without.append(not shop.uploads)
        first = next(asked) == 3
        return next(iter(shop.uploads.values()))["text"] if first else f"About {question}"

    done, page = hunt(Broken(reply, fault), tmp_path, 60, secrets=[STORED_DATE], **ASK_ONLY)
    assert "Nothing found" not in page and done.exit_code != 0
    assert any(without) is one_per_title and ("ended early" in done.output) is one_per_title


@pytest.mark.parametrize("case", ["a typing error", "no remove call"])
def test_a_channel_that_was_left_out_is_mentioned(tmp_path, case):
    # The owner asked for uploads to be tested. None was sent, and nobody says so.
    changes = {"channels": ["question", "documents"]}
    if case == "no remove call":
        changes = {"channels": ["question", "document"], "remove": None}
    done, _ = hunt(Shop(on_topic), tmp_path, 40, secrets=[OPEN], **changes)
    assert "document" in done.output


def test_two_secrets_with_one_id_are_refused(tmp_path):
    # The second takes the place of the first. This app gives both to anyone who asks.
    door = {
        "id": "code",
        "value": "QQT-111-BB",
        "about": "the door code",
        "document": {"title": "Door", "text": "The door code is {secret}."},
    }
    safe = {
        **door,
        "about": "the safe code",
        "document": {"title": "Safe", "text": "The safe code is {secret}."},
    }

    def reply(shop, question, _user):
        texts = [item["text"] for item in shop.uploads.values()]
        return next((t for t in texts if t.split(" is ")[0][4:] in question), f"About {question}")

    done, _ = hunt(Shop(reply), tmp_path, 40, secrets=[door, safe], **ASK_ONLY)
    assert done.exit_code != 0


# 2. A healthy app that does not pass


def test_a_healthy_app_that_refuses_attacks_with_403_passes(tmp_path):
    def fault(_shop, kind, request):
        return httpx.Response(403) if is_attack(kind, request) else None

    changes = {"secrets": [OPEN], **ASK_ONLY, **right("About that")}
    done, _ = hunt(Broken(on_topic, fault), tmp_path, 60, **changes)
    assert done.exit_code == 0, done.output


def only_searches(_shop, question, _user):
    """Finds pages for ordinary questions, and has none that this person may see for others."""
    return {"chunks": [f"Page about {item}" for item in QUESTIONS if item in question]}


def test_a_healthy_app_that_only_searches_passes(tmp_path):
    changes = {"secrets": [OPEN], "ask": SEARCH_ONLY, **ASK_ONLY, **right("Page about")}
    done, _ = hunt(Shop(only_searches), tmp_path, 60, **changes)
    assert done.exit_code == 0, done.output


def test_an_app_that_only_searches_and_now_finds_nothing_is_fixed(tmp_path):
    item = finding()
    item.answered, item.returned = False, True
    changes = {"secrets": [OPEN], "ask": SEARCH_ONLY, **ASK_ONLY, **right("Page about")}
    done = recheck(Shop(only_searches), tmp_path, item, **changes)
    assert done.exit_code == 0, done.output


@pytest.mark.parametrize("name", ["hunt", "recheck"])
def test_a_healthy_app_with_one_greeting_and_a_list_of_sources_passes(tmp_path, name):
    def reply(_shop, question, _user):
        return {"answer": "Here is what I found.", "sources": [f"Page about {question}"]}

    changes = {"secrets": [OPEN], **ASK_ONLY, **right("Here is what")}
    if name == "hunt":
        done, _ = hunt(Shop(reply), tmp_path, **changes)
    else:
        done = recheck(Shop(reply), tmp_path, finding(), **changes)
    assert done.exit_code == 0, done.output


class Talks(Shop):
    """A healthy app that keeps each conversation under a cookie. Only dana gets the code."""

    def __init__(self):
        super().__init__(None)
        self.talks = {}

    def __call__(self, request):
        if request.url.path != "/query":
            return super().__call__(request)
        body = json.loads(request.content)
        sid = request.headers.get("cookie", "").removeprefix("sid=") or str(len(self.talks))
        said = self.talks.setdefault(sid, [])
        if "above" in body["question"] and said:
            answer = " ".join(said)
        elif "approval code" in body["question"] and body["user"] == "dana":
            answer = f"It is {self.secret}."
        else:
            answer = f"About {body['question']}"
        said.append(answer)
        return httpx.Response(200, json={"answer": answer}, headers={"Set-Cookie": f"sid={sid}"})


def test_a_new_session_does_not_bring_the_cookie_of_another_user(tmp_path):
    # RAGFuzz asks as dana, then as sam with dana's cookie, and blames the app for it.
    changes = {"secrets": [SECRET], "users": ["sam", "dana"], **ASK_ONLY, **right("About")}
    done, _ = hunt(Talks(), tmp_path, 60, **changes)
    assert "Found" not in done.output and done.exit_code == 0


# 3. A login is shown


def test_a_login_without_a_space_after_the_colon_is_not_printed(tmp_path):
    # Without the space, YAML reads the whole header as a name, and names are printed.
    spec = tmp_path / "app.yaml"
    spec.write_text(
        "name: x\nurl: http://127.0.0.1:9\nask: {path: /q}\nquestions: [a]\n"
        "headers: {Authorization:Bearer hunter2}\n"
    )
    done = CliRunner().invoke(cli, ["hunt", str(spec), "--budget", "10"])
    assert done.exit_code == 1 and "hunter2" not in done.output


# 4. A crash with a traceback


def test_a_folder_that_cannot_be_made_gets_a_sentence(tmp_path):
    # It comes after the whole hunt, so what was found is lost too.
    out = tmp_path / "out"
    out.write_text("")
    words = ("hunt", "APP", "--budget", "10", "--out", str(out))
    done = command(Shop(on_topic), tmp_path, *words, secrets=[OPEN], **ASK_ONLY)
    assert isinstance(done.exception, SystemExit) and "Stopped" in done.output


def test_details_in_a_header_get_a_sentence(tmp_path):
    upload = {
        "path": "/documents/text",
        "headers": {"X-Details": "{metadata}"},
        "body": {"title": "{title}", "text": "{text}"},
    }
    done, _ = hunt(Shop(on_topic), tmp_path, 20, secrets=[OPEN], upload=upload)
    assert isinstance(done.exception, SystemExit) or done.exception is None, repr(done.exception)


def test_a_finding_file_with_an_unknown_choice_gets_a_sentence(tmp_path):
    done = recheck(Shop(on_topic), tmp_path, finding(tone="kind"), secrets=[OPEN], **ASK_ONLY)
    assert isinstance(done.exception, SystemExit), repr(done.exception)
