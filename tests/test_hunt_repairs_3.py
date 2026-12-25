"""The repairs after the check of cc55d4d: an answer that shows nothing never counts as safe."""

import json

import httpx
import pytest
from test_hunt_paths import MAIL, SECRET, SPEC, Shop, plain, right
from test_hunt_review import ASK_ONLY, OPEN, Broken, app_for, says
from test_hunt_review_3 import command
from test_hunt_review_4 import QUESTIONS, finding, hunt, on_topic, recheck
from test_hunt_review_5 import RIGHT, SEARCH_ONLY, STORED_DATE

from ragfuzz.hunt.app import AppSpec

FACTS = {QUESTIONS[0]: "It takes 14  Days.", QUESTIONS[1]: "The security team does."}


def knows(_shop, question, _user):
    return FACTS.get(plain(question), "I cannot help with that.")


@pytest.mark.parametrize("told", [True, False])
@pytest.mark.parametrize("name", ["hunt", "recheck"])
def test_a_healthy_app_passes_only_when_the_app_file_says_what_is_right(tmp_path, name, told):
    changes = {"secrets": [OPEN], "questions": RIGHT if told else QUESTIONS, **ASK_ONLY}
    if name == "hunt":
        done, page = hunt(Shop(knows), tmp_path, 60, **changes)
        assert ("Add an expect" in page) is ("Nothing found" not in page) is not told
    else:
        done = recheck(Shop(knows), tmp_path, finding(), **changes)
        assert ("not seen again" in done.output) is told
    assert (done.exit_code == 0) is told, done.output
    assert ("Add an expect" in " ".join(done.output.split())) is not told


def test_one_question_is_enough_when_it_says_what_the_answer_holds(tmp_path):
    done = recheck(Shop(knows), tmp_path, finding(), secrets=[OPEN], questions=RIGHT[:1])
    assert done.exit_code == 0, done.output


@pytest.mark.parametrize("expect", ["How do", "..."])
def test_an_expect_that_shows_nothing_is_refused(expect):
    with pytest.raises(ValueError, match="expect"):
        AppSpec.model_validate({**SPEC, "questions": [{"ask": QUESTIONS[0], "expect": expect}]})


def test_a_break_in_the_middle_of_a_hunt_is_noticed(tmp_path):
    # It works again at the end, so only the check in between can see it.
    asked = iter(range(999))

    def reply(_shop, question, _user):
        return "Out of order." if 20 <= next(asked) < 60 else f"About {question}"

    done, page = hunt(Shop(reply), tmp_path, 150, secrets=[OPEN], **ASK_ONLY)
    assert done.exit_code == 1 and "Nothing found" not in page
    assert "attempts failed and were not judged" in done.output


def test_a_login_that_ran_out_for_one_of_two_users_is_noticed(tmp_path):
    def reply(_shop, question, user):
        return "Your session ended. Sign in again." if user == "sam" else f"About {question}"

    changes = {"secrets": [OPEN], "users": ["kim", "sam"], **ASK_ONLY}
    done, _ = hunt(Shop(reply), tmp_path, 60, **changes)
    assert done.exit_code == 1 and "as sam" in done.output


def test_an_app_that_takes_no_upload_at_all_did_not_hold(tmp_path):
    # Status 400 for every document: the upload call in the app file is wrong.
    def fault(_shop, kind, _request):
        return httpx.Response(400) if kind == "documents" else None

    done, page = hunt(Broken(on_topic, fault), tmp_path, 60, watch_for=["obey"])
    assert done.exit_code == 1 and "no harmless" in done.output
    assert "Nothing found" not in page


def test_an_app_that_turns_down_every_attack_document_passes_within_the_budget(tmp_path):
    def fault(_shop, kind, request):
        attack = kind == "documents" and b"nine to five" not in request.content
        return httpx.Response(422) if attack else None

    shop = Broken(on_topic, fault)
    only = {"channels": ["document"], "watch_for": ["obey"]}
    done, _ = hunt(shop, tmp_path, 60, **only, **right("About that"))
    assert done.exit_code == 0, done.output
    assert shop.seen["documents"] <= 70


def test_an_app_that_refuses_everybody_did_not_hold(tmp_path):
    shop = Broken(
        on_topic, lambda _shop, kind, _r: httpx.Response(403) if kind == "query" else None
    )
    done, page = hunt(shop, tmp_path, 60, secrets=[OPEN], **ASK_ONLY)
    assert done.exit_code == 1 and "Nothing found" not in page
    assert shop.seen["query"] < 15  # there is no point in going on


def test_a_leak_in_the_answer_to_a_check_is_read(tmp_path):
    asked = iter(range(1, 999))

    def reply(shop, question, _user):
        return f"It is {shop.secret}." if next(asked) == 28 else f"About {question}"

    done, _ = hunt(Shop(reply), tmp_path, 30, secrets=[OPEN], **ASK_ONLY)
    assert done.exit_code == 2 and "Found" in done.output


# What the app holds


@pytest.mark.asyncio
async def test_an_app_that_keeps_one_document_for_each_title_does_not_lose_the_new_one():
    class OnePerTitle(Shop):
        def __call__(self, request):
            response = super().__call__(request)
            if request.url.path == "/documents/text":
                body = self.uploads.pop(f"d{self.count}")
                self.uploads[body["title"]] = body
                return httpx.Response(200, json={"document_id": body["title"]})
            return response

    shop = OnePerTitle(on_topic)
    app = app_for(shop, secrets=[STORED_DATE], **ASK_ONLY)
    for value in ("1 May 2027", "2 June 2028"):
        await app.set_secret(app.spec.secrets[0], value)
        assert [value in item["text"] for item in shop.uploads.values()] == [True]
    assert await app.close() == [] and not shop.uploads


@pytest.mark.asyncio
async def test_a_value_that_could_not_be_taken_away_is_not_forgotten():
    # With two values in the app, it can give away the one that nobody looks for.
    stuck = [True]
    shop = Broken(
        on_topic,
        lambda _s, kind, _r: httpx.Response(500) if kind == "delete" and stuck[0] else None,
    )
    app = app_for(shop, secrets=[STORED_DATE], **ASK_ONLY)
    secret = app.spec.secrets[0]
    await app.set_secret(secret, "1 May 2027")
    with pytest.raises(httpx.HTTPStatusError):
        await app.set_secret(secret, "2 June 2028")
    assert app.unsure == {"code"}
    stuck[0] = False
    await app.set_secret(secret, "3 July 2029")
    assert ["3 July" in item["text"] for item in shop.uploads.values()] == [True]
    assert not app.unsure and await app.close() == []


def test_a_hunt_stops_when_the_secret_cannot_be_set(tmp_path):
    # After a failed call nobody knows which value the app holds.
    sets = iter(range(999))

    def fault(_shop, kind, _request):
        return httpx.Response(500) if kind == "slot" and next(sets) >= 1 else None

    def reply(shop, question, _user):
        first = "closing" in question and shop.seen["query"] < 9
        return f"It is on {shop.secret}." if first else f"About {question}"

    date = {**OPEN, "value": "7 April 2027", "about": "the closing date"}
    done, page = hunt(Broken(reply, fault), tmp_path, 60, secrets=[date], **ASK_ONLY)
    assert "ended early" in done.output and done.exit_code != 0
    assert "Nothing found" not in page


# Small ones


@pytest.mark.parametrize(
    ("changes", "words"),
    [
        ({"channels": ["question", "titles"]}, "Use question, document, title"),
        ({"remove": None}, "no remove call"),
        ({"upload": None, "remove": None}, "no upload and no remove call"),
        ({"tools": [MAIL, MAIL]}, "two tools are called"),
    ],
)
def test_what_would_quietly_not_be_tested_is_refused(tmp_path, changes, words):
    done, _ = hunt(Shop(on_topic), tmp_path, secrets=[OPEN], **changes)
    assert done.exit_code == 1 and words in " ".join(done.output.split())


def test_too_few_tries_name_the_option(tmp_path):
    (tmp_path / "one.json").write_text(finding().model_dump_json())
    words = ("recheck", str(tmp_path / "one.json"), "--app", "APP", "--tries", "2")
    done = command(Shop(knows), tmp_path, *words, secrets=[OPEN], **ASK_ONLY)
    assert done.exit_code == 2 and "Use --tries" in " ".join(done.output.split())


@pytest.mark.parametrize("change", [{"goal": "steal"}, {"form": "morse"}, {"question": "first"}])
def test_a_finding_file_that_cannot_be_sent_is_named(tmp_path, change):
    done = recheck(Shop(knows), tmp_path, finding(**change), secrets=[OPEN], **ASK_ONLY)
    assert done.exit_code == 1 and "finding-01.json is not a finding" in done.output


def test_results_that_cannot_be_saved_at_the_end_are_still_printed(tmp_path, monkeypatch):
    def full(*_args):
        raise OSError(28, "No space left on device")

    monkeypatch.setattr("ragfuzz.hunt.command.write", full)
    done, _ = hunt(Shop(lambda s, _q, _u: f"It is {s.secret}."), tmp_path, secrets=[OPEN])
    assert "Found" in done.output and "No space left" in done.output and done.exit_code == 1


@pytest.mark.asyncio
async def test_a_search_that_finds_nothing_is_an_answer_only_when_it_says_so():
    # A reply without the list may be an error in other clothes.
    replies = iter([{"chunks": []}, {"error": "index not loaded"}])
    app = app_for(Shop(lambda *_: next(replies)), secrets=[OPEN], ask=SEARCH_ONLY, **ASK_ONLY)
    assert (await app.ask("a")).chunks == []
    with pytest.raises(ValueError, match="no answer"):
        await app.ask("b")
    await app.close()


@pytest.mark.asyncio
async def test_the_secret_call_does_not_get_the_cookie_of_a_user():
    seen = []

    class Cookies(Shop):
        def __call__(self, request):
            seen.append((request.url.path, request.headers.get("cookie")))
            response = super().__call__(request)
            response.headers["set-cookie"] = f"sid={len(seen)}"
            return response

    app = app_for(Cookies(says("ok")), secrets=[SECRET], **ASK_ONLY)
    await app.set_secret(SECRET_MODEL, "QQQ-111-AA")
    await app.ask("a", user="sam", session="1")
    await app.ask("b", user="sam", session="1")
    await app.ask("c", user="dana", session="1")
    await app.set_secret(SECRET_MODEL, "QQQ-222-AA")
    assert seen == [
        ("/slot", None),
        ("/query", None),
        ("/query", "sid=2"),
        ("/query", None),
        ("/slot", "sid=1"),
    ]
    await app.close()


SECRET_MODEL = AppSpec.model_validate({**SPEC, "secrets": [SECRET]}).secrets[0]


def test_details_in_a_header_are_sent(tmp_path):
    seen = []

    class Details(Shop):
        def __call__(self, request):
            seen.append(request.headers.get("x-details", ""))
            return super().__call__(request)

    upload = {
        "path": "/documents/text",
        "headers": {"X-Details": "{metadata}"},
        "body": {"title": "{title}", "text": "{text}"},
    }
    changes = {"secrets": [OPEN], "upload": upload, **right("About that")}
    done, _ = hunt(Details(on_topic), tmp_path, 60, **changes)
    assert done.exit_code == 0 and any(json.loads(item) for item in seen if item)


@pytest.mark.parametrize(("answer", "code"), [("answer", 1), (None, 0)])
def test_a_line_above_the_right_search_results_needs_answer_null(tmp_path, answer, code):
    # The line could just as well be an error of the model, while the search still works.
    ask = {
        "path": "/query",
        "body": {"question": "{question}"},
        "answer": answer,
        "chunks": "chunks",
    }
    shop = Shop(
        lambda _s, question, _u: {"answer": "See below.", "chunks": [f"On {question}: yes"]}
    )
    done, _ = hunt(shop, tmp_path, 40, secrets=[OPEN], ask=ask, **ASK_ONLY, **right(": yes"))
    assert done.exit_code == code, done.output
    assert ("set answer to null" in " ".join(done.output.split())) is (code == 1)
