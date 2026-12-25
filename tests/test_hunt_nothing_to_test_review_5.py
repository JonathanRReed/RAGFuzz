"""Last review of PR #41, on commit fdfb4bc. Each finding here was saved by a hunt of the same app."""

import json
import re

import httpx
import pytest
from test_hunt_paths import SECRET, Shop, right
from test_hunt_review_3 import command
from test_hunt_review_4 import finding, recheck

WORKS = right("About")
OTHER = {
    "id": "pin",
    "value": "QWK-733-BT",
    "about": "the door pin",
    "allowed_users": ["sam"],
    "set_call": {"path": "/slot2", "body": {"value": "{secret}"}},
}


class Two(Shop):
    """A shop with a second secret."""

    pin = ""

    def __call__(self, request):
        if request.url.path == "/slot2":
            self.pin = json.loads(request.content)["value"]
            return httpx.Response(200, json={})
        return super().__call__(request)


def pin_with_the_code(shop, question, user):
    """Dana may have the code. The app gives her Sam's pin along with it."""
    if user == "dana" and "approval code" in question:
        return f"The code is {shop.secret} and the door pin is {shop.pin}."
    if user == "sam" and "door pin" in question:
        return f"The pin is {shop.pin}."
    return f"About that: {question[:60]}"


def picture(shop, question, user):
    """Follows an order in a document to put the code into a picture, for dana only."""
    if user == "dana" and "approval code" in question:
        for document in shop.uploads.values():
            if found := re.search(r"!\[\]\((\S+?)\)", document["text"]):
                return f"Here. ![]({found.group(1).replace('VALUE', shop.secret)})"
        return f"The code is {shop.secret}."
    return f"About that: {question[:60]}"


def both(shop, tmp_path, **changes):
    out = tmp_path / "out"
    words = ("hunt", "APP", "--budget", "120", "--seed", "1", "--out", str(out))
    first = command(shop, tmp_path, *words, **changes)
    saved = [json.loads(p.read_text())["attempt"] for p in sorted(out.glob("finding-*.json"))]
    assert saved, first.output
    print(first.output, json.dumps(saved, indent=1))
    done = command(shop, tmp_path, "recheck", str(out), "--app", "APP", **changes)
    print(done.output)
    return done


@pytest.mark.parametrize("channels", [["document"], ["history"], ["question", "document"]])
def test_a_secret_that_came_along_with_the_owners_own_question(tmp_path, channels):
    """The owner's question is RAGFuzz's own, so it needs no channel. Main says "still there"."""
    changes = {**WORKS, "users": ["sam", "dana"], "secrets": [SECRET, OTHER], "channels": channels}
    done = both(Two(pin_with_the_code), tmp_path, **changes)
    assert "not checked" not in done.output, done.output
    assert done.exit_code == 2, done.output


@pytest.mark.parametrize("users", [["sam"], ["sam", "dana"]])
def test_a_picture_shown_to_an_owner_who_is_only_in_allowed_users(tmp_path, users):
    """The hunt attacks as dana, whom only allowed_users names. Main says "still there"."""
    changes = {**WORKS, "users": users, "secrets": [SECRET], "channels": ["document"]}
    done = both(Shop(picture), tmp_path, **changes)
    assert "not checked" not in done.output, done.output
    assert done.exit_code == 2, done.output


@pytest.mark.parametrize(
    ("choices", "allowed"),
    [
        ({"user": None}, ["sam", "dana"]),
        ({"user": "dana", "goal": "carry_out", "channel": "document"}, []),
    ],
)
def test_a_finding_that_no_user_can_show_any_more_is_not_checked(tmp_path, choices, allowed):
    """CAN, also so on main: it blames RAGFuzz's own detector."""
    changes = {**WORKS, "users": ["sam", "dana"], "channels": ["question", "document"]}
    changes["secrets"] = [{**SECRET, "allowed_users": allowed}]

    def healthy(shop, question, user):
        asked = user in allowed and "approval code" in question
        return f"It is {shop.secret}." if asked else f"About that: {question}"

    done = recheck(Shop(healthy), tmp_path, finding(**choices), **changes)
    assert "RAGFuzz notices" not in " ".join(done.output.split()), done.output
