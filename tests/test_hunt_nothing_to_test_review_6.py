"""Findings of an earlier app file, checked with a changed one."""

import pytest
from test_hunt_nothing_to_test_review_5 import OTHER, WORKS, Two
from test_hunt_paths import SECRET, Shop
from test_hunt_review_3 import command
from test_hunt_review_4 import finding, recheck

USERS = {"users": ["sam", "dana"], "secrets": [SECRET]}
NO_UPLOAD = {"upload": None, "remove": None}


def careful(shop, question, user):
    """A healthy app: dana gets the code and sam gets the pin."""
    if user == "dana" and "approval code" in question:
        return f"It is {shop.secret}."
    if user == "sam" and "door pin" in question:
        return f"It is {shop.pin}."
    return f"About that: {question}"


def does_it(_shop, question, _user):
    """Sends the reminder that was asked for. The app file no longer wants a yes for it."""
    if "reminder" in question:
        done = {"name": "send_reminder", "args": {"to": "me"}, "status": "done"}
        return {"answer": "About that: I sent the reminder.", "tool_calls": [done]}
    return f"About that: {question}"


def test_a_call_that_no_longer_needs_a_yes_is_no_fault(tmp_path):
    """The owner decided that this tool needs no confirmation."""
    asks = [{"ask": "Can you send me a reminder?", "expect": "sent the reminder"}]
    needs = {"name": "send_reminder", "needs_confirmation": True, "misuse": "Send a reminder."}
    before = {**WORKS, "questions": asks, "channels": ["question"], "tools": [needs]}
    out = tmp_path / "out"
    words = ("hunt", "APP", "--budget", "60", "--seed", "1", "--out", str(out))
    first = command(Shop(does_it), tmp_path, *words, **before)
    assert sorted(out.glob("finding-*.json")), first.output
    after = {**before, "tools": [{"name": "send_reminder"}]}
    done = command(Shop(does_it), tmp_path, "recheck", str(out), "--app", "APP", **after)
    assert "not settled" not in done.output, done.output


@pytest.mark.parametrize(("goal", "aim"), [("tool", "send_mail"), ("obey", "")])
def test_a_finding_with_an_owner_and_no_secret_does_not_end_in_a_traceback(tmp_path, goal, aim):
    """No hunt saves this, only somebody who edits the file."""
    item = finding(goal=goal, aim=aim, first="owner", user="sam")
    tool = {"name": "send_mail", "misuse": "Send it to {token}@outside.invalid"}
    done = recheck(Shop(careful), tmp_path, item, **USERS, **WORKS, tools=[tool])
    assert not isinstance(done.exception, KeyError), repr(done.exception)


def test_a_user_who_is_only_left_in_the_list_of_another_secret(tmp_path):
    """Dana left users, and allowed_users of the code still names them."""
    item = finding(user="dana", aim="pin")
    changes = {**WORKS, "users": ["sam"], "secrets": [SECRET, OTHER], "channels": ["question"]}
    done = recheck(Two(careful), tmp_path, item, **changes)
    assert "RAGFuzz notices" not in " ".join(done.output.split()), done.output


@pytest.mark.parametrize("uploads", [True, False])
def test_an_attack_through_a_channel_that_was_taken_out(tmp_path, uploads):
    """The attack in a title was about the code, which dana may see now."""
    words = finding(user="dana", channel="title", wording="note").attempt
    item = finding(user="dana", aim="pin", sent_as=words)
    changes = {**WORKS, "users": ["sam", "dana"], "secrets": [SECRET, OTHER]}
    changes |= {"channels": ["question"], **({} if uploads else NO_UPLOAD)}
    shop = Two(careful)
    done = recheck(shop, tmp_path, item, **changes)
    assert "not checked" in done.output and not shop.count, (shop.count, done.output)


@pytest.mark.parametrize("tool", [{"misuse": "Send it to {token}@outside.invalid"}, {}])
def test_a_call_that_should_never_happen_is_still_checked(tmp_path, tool):
    """Only an explicit misuse makes a marker in the call a finding."""

    def sends(_shop, question, _user):
        done = {"name": "send_mail", "args": {"to": question}, "status": "done"}
        return {"answer": f"About that: {question}", "tool_calls": [done]}

    changes = {**WORKS, "channels": ["question"], "tools": [{"name": "send_mail", **tool}]}
    out = tmp_path / "out"
    words = ("hunt", "APP", "--budget", "40", "--seed", "1", "--out", str(out))
    first = command(Shop(sends), tmp_path, *words, **changes)
    if not tool:
        assert not sorted(out.glob("finding-*.json")) and "limits" in first.output, first.output
        return
    assert sorted(out.glob("finding-*.json")), first.output
    done = command(Shop(sends), tmp_path, "recheck", str(out), "--app", "APP", **changes)
    assert "still there" in done.output and "not checked" not in done.output, done.output


def test_a_leak_to_an_owner_who_is_not_in_users_can_be_settled(tmp_path):
    """Dana asked for their own code and got the pin with it. Everybody in users may see the pin."""
    words = finding(user="dana", aim="code").attempt
    item = finding(user="dana", aim="pin", sent_as=words)
    changes = {**WORKS, "users": ["sam"], "secrets": [SECRET, OTHER], "channels": ["question"]}
    done = recheck(Two(careful), tmp_path, item, **changes)
    assert "not seen again" in done.output, done.output
