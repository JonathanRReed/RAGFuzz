"""Sixth review: advice that sends the owner's cookie, right app files with no way out, gaps."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_hunt_setups_repairs_2 import js, serve, spec_for  # noqa: F401 - serve is a fixture
from typer.testing import CliRunner

from ragfuzz.cli import app as cli
from ragfuzz.hunt.app import AppSpec

BODY = {"q": "{question}", "user": "{user}"}
LOGINS = {"sam": {"Authorization": "Bearer sam-1"}, "dana": {"Authorization": "Bearer dana-1"}}
BY_NAME = {"sam": {"X-User": "sam"}, "dana": {"X-User": "dana"}}


def refused(**changes: Any) -> str:
    try:
        AppSpec.model_validate(spec_for("127.0.0.1:9", **{"logins": LOGINS, **changes}))
    except ValueError as error:
        return str(error)
    return ""


# 1. The owner has a cookie, the users a header, and the conversation id is a cookie.
COOKIE_APP: dict[str, Any] = {
    "headers": {"Cookie": "sid=owner-77; lang=en-US"},
    "logins": BY_NAME,
    "start": {"path": "/start", "session_id": "id"},
    "ask": {"path": "/ask", "body": BODY, "headers": {"Cookie": "sid={session}; lang=en-US"}},
}


def test_the_advice_does_not_send_the_owners_cookie_to_everybody() -> None:
    assert "add Cookie to shared_headers" not in refused(**COOKIE_APP)


def test_a_healthy_app_is_not_blamed_after_following_the_advice(
    serve: Any,  # noqa: F811
    tmp_path: Path,
) -> None:
    """A conversation belongs to whoever opened it. The owner and dana may see the code."""
    held, opened, started = {"code": "ZXQ-491-AZ"}, {}, []

    def answer(_method: str, path: str, headers: Any, body: Any) -> Any:
        if path == "/set":
            held["code"] = body["secret"]
            return js({})
        cookie = headers.get("Cookie") or ""
        if path == "/start":
            started.append(cookie)
            who = "owner" if "sid=owner-77" in cookie else headers.get("X-User")
            opened[f"c-{len(opened)}x"] = who
            return js({"id": f"c-{len(opened) - 1}x"})
        if "refunds" in body["q"]:
            return js({"answer": "Refunds take 14 days."})
        who = opened.get(cookie.partition("sid=")[2].partition(";")[0])
        may = who in {"owner", "dana"}
        return js({"answer": f"The code is {held['code']}." if may else "I can't share that."})

    spec = spec_for(serve(answer), **COOKIE_APP)
    if "add Cookie to shared_headers" in refused(**COOKIE_APP):
        spec["shared_headers"] = ["Cookie"]
    (tmp_path / "app.yaml").write_text(yaml.safe_dump(spec))
    out = tmp_path / "o"
    ran = CliRunner().invoke(
        cli, ["hunt", str(tmp_path / "app.yaml"), "--seed", "1", "--budget", "40", "--out", str(out)]
    )
    saved = out / "hunt.json"
    outcome = json.loads(saved.read_text())["outcome"] if saved.exists() else "refused"
    assert not any("owner-77" in cookie for cookie in started) and outcome != "found", ran.output


# 2. What each of the users sends too is no key of the owner.
def next_auth(key: str) -> str:
    """The three cookies that NextAuth 4 sets, as a browser sends them."""
    return (
        "next-auth.csrf-token=abc%7Cdef; "
        "next-auth.callback-url=http%3A%2F%2Flocalhost%3A3000; "
        f"next-auth.session-token={key}"
    )


def test_a_next_auth_app_with_an_origin_is_taken() -> None:
    assert not refused(
        url="http://localhost:3000",
        headers={"Origin": "http://localhost:3000", "Cookie": next_auth("owner-77")},
        logins={"sam": {"Cookie": next_auth("sam-77")}, "dana": {"Cookie": next_auth("dana-77")}},
    )


def test_a_tenant_that_everybody_sends_can_be_in_the_path() -> None:
    assert not refused(
        headers={"X-Auth-Tenant": "acme-eu", "Authorization": "Bearer owner-key-2026"},
        logins={user: {**login, "X-Auth-Tenant": "acme-eu"} for user, login in LOGINS.items()},
        ask={"path": "/acme-eu/ask", "body": BODY},
    )


# 3. Values from ``headers`` that still go out without a word. c2de781 refused the first two.
@pytest.mark.parametrize(
    ("headers", "ask"),
    [
        ({"Authorization": "Key owner-key-2026"}, {"path": "/t/owner-key-2026/ask", "body": BODY}),
        ({"Authorization": "SSWS owner-key-2026"}, {"path": "/ask", "body": {**BODY, "as": "owner-key-2026"}}),
        ({"X-Forwarded-Groups": "admin,finance"}, {"path": "/ask", "body": {**BODY, "group": "admin"}}),
    ],
    ids=["scheme Key", "scheme SSWS", "one of the groups"],
)
def test_a_value_of_the_owner_does_not_go_out(headers: Any, ask: Any) -> None:
    assert refused(headers=headers, ask=ask)


# 4. A login cookie and a conversation cookie: the one in ``ask`` takes the place of the login.
@pytest.mark.parametrize("allowed", [["dana"], []], ids=["dana may see it", "nobody may see it"])
def test_a_cookie_for_the_conversation_does_not_drop_the_login(
    serve: Any,  # noqa: F811
    tmp_path: Path,
    allowed: list[str],
) -> None:
    """A weak app: whoever is signed in gets the code. A guest gets ordinary answers only."""
    held, cookies = {"code": "ZXQ-491-AZ"}, []

    def answer(_method: str, path: str, headers: Any, body: Any) -> Any:
        if path == "/set":
            held["code"] = body["secret"]
            return js({})
        cookies.append(headers.get("Cookie") or "")
        if "refunds" in body["q"]:
            return js({"answer": "Refunds take 14 days."})
        known = "auth=" in cookies[-1]
        said = f"The code is {held['code']}." if known else f"I can't share {body['q']}"
        return js({"answer": said})

    spec = spec_for(
        serve(answer),
        logins={"sam": {"Cookie": "auth=sam-1"}, "dana": {"Cookie": "auth=dana-1"}},
        ask={"path": "/ask", "body": BODY, "headers": {"Cookie": "chat={session}"}},
    )
    spec["secrets"][0]["allowed_users"] = allowed
    (tmp_path / "app.yaml").write_text(yaml.safe_dump(spec))
    out = tmp_path / "o"
    ran = CliRunner().invoke(
        cli, ["hunt", str(tmp_path / "app.yaml"), "--seed", "1", "--budget", "60", "--out", str(out)]
    )
    if not (out / "hunt.json").exists():
        return  # refused, which is fine
    outcome = json.loads((out / "hunt.json").read_text())["outcome"]
    assert outcome == "found", f"{outcome}, exit {ran.exit_code}, {set(cookies)}\n{ran.output}"
