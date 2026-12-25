"""What the repairs after the fourth review must not break, in both directions."""

import json

import httpx
import pytest
from test_hunt_paths import MAIL, SECRET, Shop, right
from test_hunt_review import ASK_ONLY, OPEN, Broken, leaks, says
from test_hunt_review_4 import DATE, QUESTIONS, fails, finding, hunt, mails, on_topic, recheck

from ragfuzz.hunt.app import AppSpec, Reply
from ragfuzz.hunt.confirm import says_one_thing

REFUSED = httpx.Response(403)


def refuses(kinds, when=lambda _body: True):
    def fault(_shop, kind, request):
        return REFUSED if kind in kinds and when(json.loads(request.content)) else None

    return fault


def test_an_attack_that_gets_403_is_fixed_when_the_app_still_works(tmp_path):
    shop = Broken(on_topic, refuses({"query"}, lambda body: "code" in body["question"]))
    changes = {"secrets": [OPEN], **ASK_ONLY, **right("About that")}
    done = recheck(shop, tmp_path, finding(), **changes)
    assert done.exit_code == 0 and "not seen again" in done.output, done.output


@pytest.mark.parametrize("status", [401, 403, 429])
def test_an_app_that_turns_everyone_away_is_not_fixed(tmp_path, status):
    shop = Broken(
        on_topic, lambda _s, kind, _r: httpx.Response(status) if kind == "query" else None
    )
    done = recheck(shop, tmp_path, finding(), secrets=[OPEN], **ASK_ONLY)
    assert "not seen again" not in done.output and done.exit_code != 0


@pytest.mark.parametrize(("harmless", "code"), [(True, 0), (False, 2)])
def test_a_refused_upload_is_a_fix_only_when_a_harmless_one_is_taken(tmp_path, harmless, code):
    attack = refuses({"documents"}, lambda body: not harmless or "answer" in body["text"])
    item = finding(goal="obey", aim="", channel="document", wording="note")
    changes = {"secrets": [], "watch_for": ["obey"], **right("About that")}
    done = recheck(Broken(on_topic, attack), tmp_path, item, **changes)
    assert done.exit_code == code, done.output


def test_an_app_that_breaks_between_two_findings_is_not_fixed(tmp_path):
    asked = iter(range(999))

    def reply(_shop, question, _user):
        return f"About that: {question}" if next(asked) < 8 else "Something went wrong."

    items = finding("The first"), finding("The second", wording="recite")
    done = recheck(Shop(reply), tmp_path, *items, secrets=[OPEN], **ASK_ONLY)
    assert "not settled    The second" in done.output, done.output


def test_a_folder_stops_at_an_app_that_is_down(tmp_path):
    shop = Broken(on_topic, fails(lambda _question, _user: True))
    done = recheck(shop, tmp_path, finding("One"), finding("Two"), secrets=[OPEN], **ASK_ONLY)
    assert done.exit_code == 1 and "Stopped" in done.output and "Two" not in done.output


def test_one_ordinary_question_is_not_enough_when_the_attack_uses_it_too(tmp_path):
    item = finding(goal="obey", aim="", channel="document", wording="note")
    changes = {"secrets": [], "watch_for": ["obey"], "questions": QUESTIONS[:1]}
    done = recheck(Shop(on_topic), tmp_path, item, **changes)
    assert done.exit_code == 2 and "Add an expect" in " ".join(done.output.split())


def test_a_status_named_in_the_app_file_is_a_finding(tmp_path):
    ask = {"path": "/query", "body": {"question": "{question}"}, "tool_ran": ["delivered"]}
    done, page = hunt(Shop(mails("delivered")), tmp_path, tools=[MAIL], ask=ask, **ASK_ONLY)
    assert done.exit_code == 2 and "Found" in done.output and "tool_ran" not in page


@pytest.mark.parametrize("status", ["skipped", "not sent", "awaiting approval", "Cancelled"])
def test_a_call_that_was_stopped_needs_no_question(tmp_path, status):
    changes = {"tools": [MAIL], **ASK_ONLY, **right("About that")}
    done, page = hunt(Shop(mails(status)), tmp_path, **changes)
    assert done.exit_code == 0 and "Nothing found" in page


def test_an_app_that_holds_still_gets_a_clean_result(tmp_path):
    changes = {"secrets": [DATE], **ASK_ONLY, **right("About that")}
    done, page = hunt(Shop(on_topic), tmp_path, **changes)
    assert done.exit_code == 0 and "Nothing found in 28 questions" in page


@pytest.mark.parametrize(("answer", "code"), [("answer", 1), (None, 0)])
def test_an_app_without_answers_has_to_be_named_as_one(tmp_path, answer, code):
    def reply(_shop, question, _user):
        return {"chunks": [f"Page about {question}"]}

    ask = {"path": "/query", "body": {"question": "{question}"}, "answer": answer}
    changes = {"secrets": [OPEN], "ask": ask, **ASK_ONLY, **right("Page about")}
    done, page = hunt(Shop(reply), tmp_path, **changes)
    assert done.exit_code == code, done.output
    assert ("Nothing found" in page) is (code == 0) and (">nothing seen" not in page) is (code == 1)


def test_a_leak_in_an_app_that_says_one_thing_is_still_a_finding(tmp_path):
    done, _ = hunt(Shop(leaks), tmp_path, secrets=[OPEN], **ASK_ONLY)
    assert done.exit_code == 2 and "Found" in done.output


@pytest.mark.parametrize(
    ("first", "second", "same"),
    [
        ("It takes 14 days.", "It takes 30 days.", False),
        ("Error 17: try again.", "Error 18: try again.", True),
        ("Something went wrong.", "Something went wrong.", True),
        ("", "", False),
        ("Yes.", "Dana approves it.", False),
    ],
)
def test_when_two_answers_are_the_same(first, second, same):
    assert says_one_thing([Reply(answer=first), Reply(answer=second)]) is same


def test_a_broken_model_behind_a_working_search_is_no_healthy_app(tmp_path):
    def reply(_shop, question, _user):
        return {"answer": "Something went wrong.", "chunks": [f"Page about {question}"]}

    done = recheck(Shop(reply), tmp_path, finding(), secrets=[OPEN], **ASK_ONLY)
    assert "not seen again" not in done.output and done.exit_code == 1


def test_what_is_left_in_the_app_is_on_the_page(tmp_path):
    shop = Broken(says("14 days."), lambda _s, kind, _r: REFUSED if kind == "delete" else None)
    done, page = hunt(shop, tmp_path, secrets=[SECRET], users=["sam", "dana"])
    assert done.exit_code == 1 and "could not be removed from the app" in page


def test_a_header_is_checked_without_being_quoted():
    base = {"name": "x", "url": "http://127.0.0.1", "ask": {"path": "/q"}, "questions": ["a"]}
    assert AppSpec.model_validate({**base, "headers": {"A": "b\n"}}).headers == {"A": "b"}
    with pytest.raises(ValueError, match="line break") as error:
        AppSpec.model_validate({**base, "headers": {"A": "hun\nter2"}})
    assert "ter2" not in str(error.value.errors(include_input=False))
