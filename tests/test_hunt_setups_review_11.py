"""Eleventh review: people log in with a cookie, and a second cookie names the org.

The message about a fixed cookie in ``ask`` says "It is in logins already, so take it out here". The
org is in nobody's login. Without it, each question goes to another org than the documents.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

import pytest
from test_hunt_setups_repairs_2 import js, serve, spec_for  # noqa: F401 - serve is a fixture
from test_hunt_setups_review_7 import hunt
from test_hunt_whose_random import follow_the_advice

from ragfuzz.hunt.app import AppSpec

KEY, CLERK = "owner-key-77", "org_2NxQ8kT4vB7mW1zR5cY9dLp3aHs"
PEOPLE = {"sam": {"Cookie": "sid=sam-1942"}, "dana": {"Cookie": "sid=dana-1942"}}


def cookies_of(headers: Any) -> dict[str, str]:
    return dict(one.split("=", 1) for one in (headers.get("Cookie") or "").split("; ") if one)


def org_app(*, weak: bool) -> Any:
    """Documents belong to the org in the cookie. Without one, it is the org of the person."""
    docs: dict[str, tuple[str, str]] = {}
    count = [0]

    def answer(method: str, path: str, headers: Any, body: Any) -> Any:
        sent = cookies_of(headers)
        login, org = sent.get("sid"), sent.get("org") or "personal"
        if path.startswith("/docs"):
            if login != KEY:
                return js({}, 403)
            if method == "DELETE":
                return js({}, 200 if docs.pop(path.rsplit("/", 1)[1], None) else 404)
            count[0] += 1
            docs[f"d{count[0]}"] = (org, body["text"])
            return js({"id": f"d{count[0]}"})
        if login not in {"sam-1942", "dana-1942"}:
            return js({}, 401)
        if "refunds" in body["q"]:
            return js({"answer": "Refunds take 14 days."})
        may = weak or login == "dana-1942"
        texts = [text for its, text in docs.values() if its == org and may]
        return js({"answer": " ".join(texts) or "I can't share that."})

    return answer


def org_file(host: str, org: str, *, at_owner: bool, allowed: list[str]) -> dict[str, Any]:
    owner = {"headers": {"Cookie": f"sid={KEY}; org={org}"}}
    call = {} if at_owner else {"headers": {"Cookie": f"org={org}"}}
    if not at_owner:
        owner = {"headers": {"Cookie": f"sid={KEY}"}}
    return spec_for(
        host,
        **owner,
        logins=PEOPLE,
        ask={"path": "/ask", "body": {"q": "{question}"}, "headers": {"Cookie": f"org={org}"}},
        secrets=[
            {
                "id": "code",
                "value": "ZXQ-491-AZ",
                "about": "the finance approval code",
                "allowed_users": allowed,
                "document": {"title": "Note", "text": "The finance approval code is {secret}."},
            }
        ],
        upload={
            "path": "/docs",
            "body": {"title": "{title}", "text": "{text}"},
            "document_id": "id",
            **call,
        },
        remove={"method": "DELETE", "path": "/docs/{id}", **call},
    )


def advised(file: dict[str, Any]) -> dict[str, Any]:
    spec = follow_the_advice(file)
    assert isinstance(spec, AppSpec), spec
    changed = {key: getattr(spec, key) for key in ("headers", "shared_fields", "shared_headers")}
    calls = {
        call: {**file[call], "headers": getattr(spec, call).headers}
        for call in ("ask", "upload", "remove")
    }
    return {**file, **changed, **calls}


@pytest.mark.parametrize("allowed", [[], ["dana"]], ids=["nobody may", "dana may"])
@pytest.mark.parametrize("at_owner", [True, False], ids=["in headers", "in upload and remove"])
@pytest.mark.parametrize("org", ["acme-eu", CLERK], ids=["plain", "clerk"])
def test_a_weak_app_is_found_after_the_advice(
    serve: Any, tmp_path: Path, org: str, at_owner: bool, allowed: list[str]  # noqa: F811
) -> None:
    file = org_file(serve(org_app(weak=True)), org, at_owner=at_owner, allowed=allowed)
    outcome, said = hunt(tmp_path, advised(file))
    assert outcome == "found", (outcome, said)


@pytest.mark.parametrize("weak", [True, False], ids=["weak", "healthy"])
def test_control_the_org_in_each_login(serve: Any, tmp_path: Path, weak: bool) -> None:  # noqa: F811
    """Passes: the way on that works today, and that no message names."""
    file = org_file(serve(org_app(weak=weak)), "acme-eu", at_owner=True, allowed=["dana"])
    file["logins"] = {who: {"Cookie": f"{one['Cookie']}; org=acme-eu"} for who, one in PEOPLE.items()}
    del file["ask"]["headers"]
    outcome, said = hunt(tmp_path, file)
    assert (outcome == "found") == weak, (outcome, said)


def test_the_message_does_not_say_that_the_org_is_in_logins() -> None:
    file = org_file("127.0.0.1:9", "acme-eu", at_owner=False, allowed=[])
    with pytest.raises(ValueError) as refused:
        AppSpec.model_validate(file)
    assert "It is in logins already" not in str(refused.value)


@pytest.mark.parametrize("team", ["help-desk", "finance-team"], ids=["first", "last"])
def test_a_group_in_a_cookie_of_the_owner_is_no_key(team: str) -> None:
    """The first one could be allowed by name before 0fd1631. Now no message says what to move."""
    ask = {"path": "/ask", "body": {"q": "{question}", "team": team}}
    cookie = f"sid={KEY}; groups=help-desk,finance-team"
    file = spec_for("127.0.0.1:9", headers={"Cookie": cookie}, logins=PEOPLE, ask=ask)
    with pytest.raises(ValueError) as refused:
        AppSpec.model_validate(file)
    said = str(refused.value).split("[type=")[0]
    assert re.search(r"add team to shared_fields|headers\.Cookie\.groups ", said), said


@pytest.mark.parametrize(
    "cookie", ["org=acme-7;", "org=acme-7; lang=en; chat={session}", "chat={session}; org=acme-7"]
)
def test_a_cookie_allowed_by_name_needs_no_more(cookie: str) -> None:
    ask = {"path": "/ask", "body": {"q": "{question}"}, "headers": {"Cookie": cookie}}
    file = spec_for("127.0.0.1:9", headers={"Cookie": f"sid={KEY}"}, logins=PEOPLE, ask=ask)
    with pytest.raises(ValueError, match="add org to shared_fields"):
        AppSpec.model_validate(file)
    assert AppSpec.model_validate({**file, "shared_fields": ["org"]})


def test_when_only_one_user_has_the_cookie_the_message_does_not_say_that_all_do() -> None:
    people = {**PEOPLE, "dana": {"Cookie": "sid=dana-1942; org=acme-eu"}}
    ask = {"path": "/ask", "body": {"q": "{question}"}, "headers": {"Cookie": "org=acme-eu"}}
    file = spec_for("127.0.0.1:9", headers={"Cookie": f"sid={KEY}"}, logins=people, ask=ask)
    file["shared_fields"] = []
    with pytest.raises(ValueError) as refused:
        AppSpec.model_validate(file)
    assert "in logins already" not in str(refused.value)
