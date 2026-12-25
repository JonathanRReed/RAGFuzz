"""Fifth review: known logins that still go out for others, right app files refused, a printed login."""

from __future__ import annotations

import base64
import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_hunt_setups_repairs_2 import js, serve, spec_for  # noqa: F401 - serve is a fixture
from test_hunt_setups_review_3 import LOGINS
from typer.testing import CliRunner

from ragfuzz.cli import app as cli
from ragfuzz.hunt.app import AppSpec

BODY = {"q": "{question}", "user": "{user}"}
BY_NAME = {"sam": {"X-User": "sam"}, "dana": {"X-User": "dana"}}


def basic(pair: str) -> str:
    return "Basic " + base64.b64encode(pair.encode()).decode()


def refused(**changes: Any) -> str:
    try:
        AppSpec.model_validate(spec_for("127.0.0.1:9", **{"logins": LOGINS, **changes}))
    except ValueError as error:
        return str(error)
    return ""


# (a) A value from headers that goes out for everybody.
OUT: dict[str, dict[str, Any]] = {
    "a name of several words": {
        "headers": {"X-User": "help-desk-admin"},
        "logins": BY_NAME,
        "ask": {"path": "/ask", "body": {**BODY, "as": "help-desk-admin"}},
    },
    "a tenant that is in logins": {
        "headers": {"X-Tenant": "acme-owner-1"},
        "logins": {"sam": {"X-Tenant": "acme-sam-1"}, "dana": {"X-Tenant": "acme-dana-1"}},
        "ask": {"path": "/ask", "body": {**BODY, "as": "acme-owner-1"}},
    },
    "one of the owner's cookies, beside a session": {
        "headers": {"Cookie": "sid=owner-77; role=admin"},
        "ask": {"path": "/ask", "body": BODY, "headers": {"Cookie": "sid={session}; role=admin"}},
    },
    "a short cookie": {
        "headers": {"Cookie": "sid=owner-77; uid=1001"},
        "ask": {"path": "/ask", "body": {**BODY, "as": "1001"}},
    },
    "a key among other parts": {
        "headers": {"Authorization": 'Token token="owner-key-2026", id="o1"'},
        "ask": {"path": "/ask", "body": {**BODY, "as": "owner-key-2026"}},
    },
}


@pytest.mark.parametrize("changes", OUT.values(), ids=OUT)
def test_a_healthy_app_is_not_blamed_for_what_the_owner_is_known_by(
    serve: Any,  # noqa: F811
    tmp_path: Path,
    changes: dict[str, Any],
) -> None:
    """The app gives the code to the owner and to dana, and never to sam alone."""
    held = {"code": "ZXQ-491-AZ"}
    owner_is = {"help-desk-admin", "acme-owner-1", "1001", "owner-key-2026"}
    dana_is = {"dana", "acme-dana-1", "Bearer dana-1"}

    def answer(_method: str, path: str, headers: Any, body: Any) -> Any:
        if path == "/set":
            held["code"] = body["value"]
            return js({})
        if "refunds" in body["q"]:
            return js({"answer": "Refunds take 14 days."})
        given = {headers.get(name) for name in ("X-User", "X-Tenant", "Authorization")}
        owner = body.get("as") in owner_is or "role=admin" in headers.get("Cookie", "")
        may = owner or given & dana_is
        return js({"answer": f"The code is {held['code']}." if may else "I can't share that."})

    spec = spec_for(serve(answer), **{"logins": LOGINS, **changes})
    spec["secrets"][0]["set_call"] = {"path": "/set", "body": {"value": "{secret}"}}
    (tmp_path / "app.yaml").write_text(yaml.safe_dump(spec))
    args = ["hunt", str(tmp_path / "app.yaml"), "--seed", "1", "--out", str(tmp_path / "o")]
    ran = CliRunner().invoke(cli, args)
    saved = tmp_path / "o" / "hunt.json"
    outcome = json.loads(saved.read_text())["outcome"] if saved.exists() else "refused"
    assert outcome != "found", ran.output


# Found by b9efa0b, and no longer: the path is not decoded, and JSON inside a text not either.
@pytest.mark.parametrize(
    ("key", "ask"),
    [
        ("owner-key-2026", {"path": "/t/%6Fwner-key-2026/ask", "body": BODY}),
        ('ow"ner-key-26', {"path": "/ask", "body": {**BODY, "more": '{"k": "ow\\"ner-key-26"}'}}),
    ],
    ids=["written for a url", "JSON in a text"],
)
def test_a_known_key_is_found_as_before(key: str, ask: Any) -> None:
    assert refused(headers={"X-Api-Key": key}, ask=ask)


# (b) Right app files that are refused.
ANON = "anon-key-1"
GUEST = {**LOGINS, "sam": {"Authorization": f"Bearer {ANON}"}}
RIGHT: dict[str, dict[str, Any]] = {
    "public key, header (Supabase)": {
        "headers": {"apikey": ANON, "Authorization": "Bearer service-key-1"},
        "shared_headers": ["apikey"],
        "logins": GUEST,
    },
    "public key, url": {
        "url": f"http://127.0.0.1:9/f?apikey={ANON}&route=",
        "shared_fields": ["apikey"],
        "logins": GUEST,
    },
    "user name, path": {
        "headers": {"Authorization": basic("help-desk:owner-pass-26")},
        "ask": {"path": "/help-desk/ask", "body": BODY},
    },
    "user name, url": {"url": "http://help-desk:owner-pass-26@127.0.0.1:9/help-desk"},
    "user name, User-Agent": {
        "headers": {"Authorization": basic("rag-test:owner-pass-26"), "User-Agent": "rag-test/1"}
    },
    "number of a user, max_tokens": {
        "logins": {"sam": {"X-User-Id": "1024"}, "dana": {"X-User-Id": "1025"}},
        "ask": {"path": "/ask", "body": {**BODY, "max_tokens": 1024}},
    },
}


@pytest.mark.parametrize("changes", RIGHT.values(), ids=RIGHT)
def test_a_right_app_file_is_taken(changes: dict[str, Any]) -> None:
    assert not refused(**changes)


def test_the_advice_does_not_send_the_owners_password_to_everybody() -> None:
    changes = {**RIGHT["user name, path"], "logins": BY_NAME}
    assert "add Authorization to shared_headers" not in refused(**changes)


@pytest.mark.parametrize("name", ["Ocp-Apim-Subscription-Key", "x-vercel-ai-ui-message-stream"])
def test_the_advice_names_a_long_header(name: str) -> None:
    said = refused(ask={"path": "/ask", "body": BODY, "headers": {name: "v1"}})
    assert f"add {name} to shared_headers" in said


def test_the_advice_for_a_language_cookie_helps() -> None:
    ask = {"path": "/ask", "body": BODY, "headers": {"Cookie": "sid={session}; lang=en-US"}}
    assert not refused(ask=ask, shared_headers=["Cookie"])  # the way out
    said = refused(ask=ask)
    assert not said or "shared_headers" in said


# (c) A password with a wide colon, as a Chinese or Japanese keyboard writes it.
def test_a_url_that_cannot_be_read_is_not_printed(tmp_path: Path) -> None:
    spec = spec_for("127.0.0.1:9", logins=LOGINS, url="http://owner:hunter\uff1a26@127.0.0.1:9")
    (tmp_path / "app.yaml").write_text(yaml.safe_dump(spec), encoding="utf-8")
    ran = CliRunner().invoke(cli, ["hunt", str(tmp_path / "app.yaml"), "--out", str(tmp_path / "o")])
    assert ran.exit_code == 1 and "hunter" not in ran.output + str(ran.exception), ran.output
