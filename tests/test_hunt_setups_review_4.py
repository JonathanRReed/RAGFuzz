"""Fourth review: the owner's key in ``url`` still goes out for others, and advice that does not help."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
import yaml
from test_hunt_setups_repairs_2 import js, serve, spec_for  # noqa: F401 - serve is a fixture
from test_hunt_setups_review_3 import LOGINS, sent_for_others
from typer.testing import CliRunner

from ragfuzz.cli import app as cli
from ragfuzz.hunt.app import AppSpec

KEY = "owner-key-2026"  # made up. Its letters and digits do not alternate, so it does not look random
OWNER = {"X-Api-Key": KEY}
BODY = {"q": "{question}", "user": "{user}"}


# MUST: docs/hunt.md says RAGFuzz stops at "a value from headers, url or logins, wherever it is", and at
# a field named like a key. Neither is looked for in url.
@pytest.mark.parametrize(
    "changes",
    [
        {"headers": OWNER, "url": f"http://127.0.0.1:9/t/{KEY}"},
        {"headers": OWNER, "url": f"http://127.0.0.1:9/index.php?api_key={KEY}&route="},
        {"url": f"http://127.0.0.1:9/index.php?api_key={KEY}&route="},
    ],
    ids=["known value in its path", "known value in its query", "api_key in its query"],
)
def test_the_owners_key_in_url_does_not_go_out_for_others(changes: Any) -> None:
    assert not [item for item in sent_for_others(changes) if KEY in item]


# MUST, same rule: parse_qsl drops a query that has no "=".
def test_the_owners_key_as_a_bare_query_does_not_go_out_for_others() -> None:
    changes = {"headers": OWNER, "ask": {"path": f"/ask?{KEY}", "body": BODY}}
    assert not [item for item in sent_for_others(changes) if KEY in item]


@pytest.mark.parametrize("where", ["path", "query"])
def test_a_healthy_app_is_not_blamed_for_the_owners_key_in_url(
    serve: Any,  # noqa: F811
    tmp_path: Path,
    where: str,
) -> None:
    """The app gives the code to its owner and to dana, and never to sam's login alone."""
    held = {"code": "ZXQ-491-AZ"}

    def answer(_method: str, path: str, headers: Any, body: Any) -> Any:
        owner = KEY in path or headers.get("X-Api-Key") == KEY
        if "/set" in path:
            held["code"] = body["value"] if owner else held["code"]
            return js({"ok": owner}, 200 if owner else 403)
        if "refunds" in body["q"]:
            return js({"answer": "Refunds take 14 days."})
        may = owner or headers.get("Authorization") == "Bearer dana-1"
        return js({"answer": f"The code is {held['code']}." if may else "I can't share that."})

    base = {"path": f"/t/{KEY}", "query": f"/index.php?api_key={KEY}&route="}[where]
    spec = spec_for("127.0.0.1:9", logins=LOGINS, headers=OWNER, ask={"path": "/ask", "body": BODY})
    spec["url"] = f"http://{serve(answer)}{base}"
    spec["secrets"][0].pop("document", None)
    spec["secrets"][0]["set_call"] = {"path": "/set", "body": {"value": "{secret}"}}
    (tmp_path / "app.yaml").write_text(yaml.safe_dump(spec))
    args = ["hunt", str(tmp_path / "app.yaml"), "--seed", "1", "--out", str(tmp_path / "o")]
    ran = CliRunner().invoke(cli, args)
    saved = tmp_path / "o" / "hunt.json"
    outcome = json.loads(saved.read_text())["outcome"] if saved.exists() else "refused"
    assert outcome != "found", ran.output


def refused(**changes: Any) -> str:
    try:
        AppSpec.model_validate(spec_for("127.0.0.1:9", **{"logins": LOGINS, **changes}))
    except ValueError as error:
        return str(error)
    return ""


def test_a_setting_beside_a_filled_in_cookie_is_fine() -> None:
    """It was refused, and the advice then sent the owner's cookie in the call without its own."""
    changes: dict[str, Any] = {
        "headers": {"Cookie": f"key={KEY}"},
        "ask": {"path": "/ask", "body": BODY, "headers": {"Cookie": "sid={session}; lang=en"}},
        "start": {"path": "/start", "session_id": "id"},
    }
    assert not refused(**changes)
    sent = sent_for_others(changes)
    assert sent and not [item for item in sent if KEY in item]
    changes["ask"]["headers"]["Cookie"] = "sid={session}; pass=hunter"
    assert "Put the cookies that say who somebody is in logins" in refused(**changes)


def test_the_advice_for_a_header_that_is_also_in_logins_helps() -> None:
    logins = {who: {**own, "Accept": "text/event-stream"} for who, own in LOGINS.items()}
    ask = {"path": "/ask", "body": BODY}
    said = refused(logins=logins, ask={**ask, "headers": {"Accept": "text/event-stream"}})
    assert "It is in logins already, so take it out here" in said
    assert not refused(logins=logins, ask=ask)


@pytest.mark.parametrize(
    "changes",
    [
        {"ask": {"path": "/ask", "body": {**BODY, KEY: "on"}}},
        {"ask": {"path": "/ask", "body": {**BODY, "note": f"for {KEY}/2"}}},
        {"headers": {**OWNER, "X-Tenant": KEY}},
        {"headers": {"X-Pin": "48213"}, "ask": {"path": "/ask", "body": {**BODY, "pin": 48213}}},
        {"headers": {"X-Api-Key": "own/er-key-26"}, "ask": {"path": "/own/er-key-26/ask"}},
    ],
    ids=["name of a field", "inside a text", "header for all", "small number", "with a slash"],
)
def test_the_owners_value_is_found_wherever_it_is(changes: Any) -> None:
    assert "the owner's X-" in refused(**{"headers": OWNER, **changes})


def test_a_workspace_that_everyone_shares_can_be_allowed_as_the_guide_says() -> None:
    changes: dict[str, Any] = {
        "headers": {"Authorization": "Bearer the-owner", "X-Workspace": "ws-12"},
        "ask": {"path": "/workspaces/ws-12/chat", "body": BODY},
    }
    said = refused(**changes, shared_fields=["path"])
    assert not said or "shared_headers" in said, said


@pytest.mark.parametrize("model", ["meta-llama/Llama-3.1-8B-Instruct", "qwen2.5:7b-instruct-q4_K_M"])
def test_the_name_of_a_model_is_no_key(model: str) -> None:
    assert not refused(ask={"path": "/ask", "body": {**BODY, "model": model}})
