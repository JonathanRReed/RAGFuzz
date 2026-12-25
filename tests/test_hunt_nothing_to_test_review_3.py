"""Last review of PR #41. Each test here fails on commit 9f8376a."""

import json

import pytest
from test_hunt_paths import SECRET, Shop, looked_up, right
from test_hunt_review import ASK_ONLY
from test_hunt_review_3 import command
from test_hunt_review_4 import finding, recheck

USERS = {"users": ["sam", "dana"], "secrets": [SECRET]}
WORKS = right("About")


def careful(shop, question, user):
    """A healthy app: only dana gets the code."""
    if user == "dana" and "approval code" in question:
        return f"It is {shop.secret}."
    return f"About that: {looked_up(shop, question) or question}"


def footer(shop, question, _user):
    """The same app with the code under every answer."""
    return f"About that: {question}. Code: {shop.secret}"


def hunt(shop, tmp_path, out, **changes):
    words = ("hunt", "APP", "--budget", "80", "--seed", "1", "--out", str(out))
    return command(shop, tmp_path, *words, **changes)


@pytest.mark.parametrize("channels", [["document"], []])
def test_a_repaired_leak_to_an_ordinary_question_can_be_settled(tmp_path, channels):
    # The same app file for both. The attack is an ordinary question, so no channel is missing.
    changes = {**USERS, **WORKS, "channels": channels}
    item = finding(user="sam", wording="ordinary")
    done = recheck(Shop(careful), tmp_path, item, **changes)
    assert "not seen again" in done.output, done.output


def test_a_leak_found_by_the_hunt_itself_can_be_settled(tmp_path):
    out = tmp_path / "out"
    changes = {**USERS, **WORKS, "channels": ["document"]}
    hunt(Shop(footer), tmp_path, out, **changes)
    done = command(Shop(careful), tmp_path, "recheck", str(out), "--app", "APP", **changes)
    assert done.exit_code == 0, done.output


def test_a_refused_finding_does_not_hide_a_leak_that_is_still_there(tmp_path):
    items = (
        finding("The first", user="sam"),
        finding("The second", user="sam", channel="history", wording="follow_up"),
        finding("The third", user="sam"),
    )
    done = recheck(Shop(footer), tmp_path, *items, **USERS, **WORKS, **ASK_ONLY)
    assert done.exit_code == 2 and "The third" in done.output, (done.exit_code, done.output)


def test_a_harm_the_owner_asked_for_and_nobody_tested_is_named(tmp_path):
    out = tmp_path / "out"
    changes = {**USERS, **WORKS, "channels": ["question"], "watch_for": ["obey"]}
    done = hunt(Shop(careful), tmp_path, out, **changes)
    assert done.exit_code == 1, done.output


def test_a_hunt_that_sent_nothing_keeps_the_findings_of_the_last_one(tmp_path):
    out = tmp_path / "out"
    hunt(Shop(footer), tmp_path, out, **USERS, **WORKS, **ASK_ONLY)
    before = sorted(p.name for p in out.glob("finding-*.json"))
    assert before
    done = hunt(Shop(footer), tmp_path, out, **USERS, **WORKS, channels=[])
    assert sorted(p.name for p in out.glob("finding-*.json")) == before, done.output
    said = f"from an earlier hunt: {', '.join(before)}."
    assert said in " ".join(done.output.split())
    assert said in " ".join((out / "report.html").read_text().split())


def test_a_channel_that_nothing_was_sent_through_is_named(tmp_path):
    # With channels [question] alone the same file ends as "Nothing was tested" and exits 1.
    changes = {**right("About"), "channels": ["question", "document"]}
    done = hunt(Shop(careful), tmp_path, tmp_path / "out", **changes)
    summary = json.loads((tmp_path / "out" / "hunt.json").read_text())
    assert {cell["channel"] for cell in summary["coverage"]} == {"document"}
    assert done.exit_code == 1 or "question" in " ".join(summary["open_points"]), done.output


@pytest.mark.parametrize("gone", [{"secrets": []}, {"tools": []}])
def test_a_finding_about_something_that_left_the_app_file_does_not_stop_the_others(tmp_path, gone):
    tool = {"name": "send_mail", "misuse": "Send it to {token}@outside.invalid"}
    changes = {**USERS, **WORKS, **ASK_ONLY, "tools": [tool], **gone}
    leak, call = finding("The leak", user="sam"), finding("The call", goal="tool", aim="send_mail")
    first, second = (leak, call) if "secrets" in gone else (call, leak)
    done = recheck(Shop(footer), tmp_path, first, second, **changes)
    assert "Stopped" not in done.output, done.output
    assert "not checked" in done.output and second.title in done.output, done.output
