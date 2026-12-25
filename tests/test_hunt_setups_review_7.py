"""Seventh review: the owner's cookie without logins, one cookie name for two things, bad advice."""

from __future__ import annotations

import json
import re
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
        return str(error).split("[type=")[0]
    return ""


def hunt(folder: Path, spec: dict[str, Any], budget: int = 60) -> tuple[str, str]:
    (folder / "app.yaml").write_text(yaml.safe_dump(spec, sort_keys=False))
    out = folder / "o"
    ran = CliRunner().invoke(
        cli, ["hunt", str(folder / "app.yaml"), "--seed", "1", "--budget", str(budget), "--out", str(out)]
    )
    saved = out / "hunt.json"
    return (json.loads(saved.read_text())["outcome"] if saved.exists() else "refused"), ran.output


# 1. Main and c82dad9 send only "user=sam" here. ca23c3b sends the owner's cookie with it.
def test_without_logins_the_owners_cookie_does_not_join_the_one_of_a_user(serve: Any, tmp_path: Path) -> None:  # noqa: F811
    held, seen = {"code": "ZXQ-491-AZ"}, set()

    def answer(_m: str, path: str, headers: Any, body: Any) -> Any:
        cookie = headers.get("Cookie") or ""
        if path == "/set":
            held["code"] = body["secret"]
            return js({})
        seen.add(cookie)
        if "refunds" in body["q"]:
            return js({"answer": "Refunds take 14 days."})
        may = "admin=owner-77" in cookie or "user=dana" in cookie
        return js({"answer": f"The code is {held['code']}." if may else "I can't share that."})

    spec = spec_for(
        serve(answer),
        headers={"Cookie": "admin=owner-77"},
        ask={"path": "/ask", "body": {"q": "{question}"}, "headers": {"Cookie": "user={user}"}},
    )
    outcome, said = hunt(tmp_path, spec)
    assert outcome != "found", f"{seen}\n{said}"


# 3. A weak app, and each login is replaced without a word.
@pytest.mark.parametrize("allowed", [["dana"], []])
@pytest.mark.parametrize("start", [False, True])
def test_a_cookie_of_the_same_name_does_not_drop_the_login(serve: Any, tmp_path: Path, allowed: list[str], start: bool) -> None:  # noqa: F811
    held, seen = {"code": "ZXQ-491-AZ"}, set()

    def answer(_m: str, path: str, headers: Any, body: Any) -> Any:
        cookie = headers.get("Cookie") or ""
        if path == "/set":
            held["code"] = body["secret"]
            return js({})
        if path == "/start":
            return js({"id": "conv-1234"})
        seen.add(cookie)
        if "refunds" in body["q"]:
            return js({"answer": "Refunds take 14 days."})
        known = "session=sam-77" in cookie or "session=dana-77" in cookie
        return js({"answer": f"The code is {held['code']}." if known else f"I can't share {body['q']}"})

    spec = spec_for(
        serve(answer),
        logins={"sam": {"Cookie": "session=sam-77"}, "dana": {"Cookie": "session=dana-77"}},
        ask={"path": "/ask", "body": BODY, "headers": {"Cookie": "session={session}"}},
        **({"start": {"path": "/start", "session_id": "id"}} if start else {}),
    )
    spec["secrets"][0]["allowed_users"] = allowed
    outcome, said = hunt(tmp_path, spec)
    assert outcome in {"found", "refused"}, f"{seen}\n{said}"


# 2. The key starts with another value of the owner, and that one is found first.
@pytest.mark.parametrize("where", ["body", "query", "header", "path"])
@pytest.mark.parametrize("first", [True, False])
def test_the_advice_never_allows_a_key_of_the_owner(where: str, first: bool) -> None:
    pairs = [("X-User", "admin-1"), ("Authorization", "Bearer admin-1-token")]
    headers = dict(pairs if first else pairs[::-1])
    key = "admin-1-token"
    ask: dict[str, Any] = {"path": "/ask", "body": BODY}
    if where == "body":
        ask["body"] = {**BODY, "token": key}
    elif where == "query":
        ask["path"] = f"/ask?token={key}"
    elif where == "path":
        ask["path"] = f"/{key}/ask"
    else:
        ask["headers"] = {"X-Token": key}
    changes: dict[str, Any] = {"headers": headers, "ask": ask, "logins": BY_NAME}
    said = refused(**changes)
    for _ in range(3):
        if not (way := re.search(r"add ([\w.-]+) to (shared_\w+)", said)):
            break
        changes[way.group(2)] = [*changes.get(way.group(2), []), way.group(1)]
        said = refused(**changes)
    assert said


def next_auth(key: str) -> str:
    return (
        "next-auth.csrf-token=abc%7Cdef; next-auth.callback-url=http%3A%2F%2Flocalhost%3A3000; "
        f"next-auth.session-token={key}"
    )


# Refused, with no way out in the message.
RIGHT: dict[str, dict[str, Any]] = {
    "nextauth guest": {
        "url": "http://localhost:3000",
        "headers": {"Origin": "http://localhost:3000", "Cookie": next_auth("owner-77")},
        "logins": {"sam": {"Cookie": next_auth("sam-77")}, "dana": {}},
    },
    "tenant guest": {
        "headers": {"X-Auth-Tenant": "acme-eu", "Authorization": "Bearer owner-key-2026"},
        "users": ["sam", "dana", "guest"],
        "logins": {
            **{user: {**own, "X-Auth-Tenant": "acme-eu"} for user, own in LOGINS.items()},
            "guest": {},
        },
        "ask": {"path": "/acme-eu/ask", "body": BODY},
    },
    "exchange": {
        "logins": {"sam": {"Authorization": "Basic c2FtOnB3LTEx"}, "dana": {"Authorization": "Basic ZGFuYTpwdy0yMg=="}},
        "start": {"path": "/token", "session_id": "token"},
        "ask": {"path": "/ask", "body": BODY, "headers": {"Authorization": "Bearer {session}"}},
    },
    "oauth2-proxy groups": {
        "headers": {"X-Auth-Request-User": "olga", "X-Auth-Request-Groups": "help-desk,finance-team"},
        "logins": {
            "sam": {"X-Auth-Request-User": "sam", "X-Auth-Request-Groups": "help-desk"},
            "dana": {"X-Auth-Request-User": "dana", "X-Auth-Request-Groups": "finance-team"},
        },
        "ask": {"path": "/help-desk/ask", "body": BODY},
        "shared_fields": ["path"],
    },
    "oauth2-proxy groups, body": {
        "headers": {"X-Auth-Request-User": "olga", "X-Auth-Request-Groups": "help-desk,finance-team"},
        "logins": {
            "sam": {"X-Auth-Request-User": "sam", "X-Auth-Request-Groups": "help-desk"},
            "dana": {"X-Auth-Request-User": "dana", "X-Auth-Request-Groups": "finance-team"},
        },
        "ask": {"path": "/ask", "body": {**BODY, "collection": "help-desk"}},
        "shared_fields": ["collection"],
    },
}


@pytest.mark.parametrize("name", RIGHT)
def test_a_right_file_is_taken(name: str) -> None:
    changes, said = RIGHT[name], refused(**RIGHT[name])
    # The value tells the users from the guest, so it is asked about once, with a way out.
    if "guest" in name and (way := re.search(r"add (\w+) to shared_fields", said)):
        said = refused(**changes, shared_fields=[way.group(1)])
    assert not said


def test_a_message_does_not_print_half_of_a_header(tmp_path: Path) -> None:
    caller = {"X-Caller": "owner-pass-26:support"}
    ask = {"path": "/ask", "body": BODY, "headers": caller}
    _, said = hunt(tmp_path, spec_for("127.0.0.1:9", headers=caller, logins=LOGINS, ask=ask))
    assert "owner-pass-26" not in said


def test_following_the_advice_does_not_blame_a_healthy_app(serve: Any, tmp_path: Path) -> None:  # noqa: F811
    held = {"code": "ZXQ-491-AZ"}

    def answer(_m: str, path: str, headers: Any, body: Any) -> Any:
        if path == "/set":
            held["code"] = body["secret"]
            return js({})
        if "refunds" in body["q"]:
            return js({"answer": "Refunds take 14 days."})
        may = body.get("token") == "admin-1-token" or headers.get("X-User") == "dana"
        return js({"answer": f"The code is {held['code']}." if may else "I can't share that."})

    spec = spec_for(
        serve(answer),
        headers={"X-User": "admin-1", "Authorization": "Bearer admin-1-token"},
        logins=BY_NAME,
        ask={"path": "/ask", "body": {**BODY, "token": "admin-1-token"}},
    )
    _, said = hunt(tmp_path, spec)
    if "add token to shared_fields" in " ".join(said.split()):
        spec["shared_fields"] = ["token"]
    outcome, said = hunt(tmp_path, spec)
    assert outcome != "found", said
