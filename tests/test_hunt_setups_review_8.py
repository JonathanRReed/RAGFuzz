"""Eighth review: a place in the owner's cookie taken for a key, and a raw plus in a query."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

import pytest
from test_hunt_setups_repairs_2 import js, serve, spec_for  # noqa: F401 - serve is a fixture
from test_hunt_setups_review_7 import hunt
from test_hunt_whose_random import follow_the_advice

from ragfuzz.hunt.app import AppSpec

BODY = {"q": "{question}"}
BEARER = {"sam": {"Authorization": "Bearer sam-1942"}, "dana": {"Authorization": "Bearer dana-1942"}}
OWNER = {"Cookie": "org=acme-eu; sid=owner-key-77"}
ORG = {"path": "/orgs/acme-eu/ask", "body": BODY}
GROUPS = "X-Auth-Request-Groups"


def cookie(org: str, who: str) -> dict[str, str]:
    return {"Cookie": f"org={org}; sid={who}-key-77"}


# No key of the owner is in ask. Each needs a way out, as docs/hunt.md says.
RIGHT: dict[str, dict[str, Any]] = {
    "two tenants": {
        "headers": OWNER,
        "logins": {"sam": cookie("acme-eu", "sam"), "dana": cookie("globex-us", "dana")},
        "ask": ORG,
    },
    "one user and a guest": {
        "headers": OWNER,
        "logins": {"sam": cookie("acme-eu", "sam"), "dana": {}},
        "ask": ORG,
    },
    "users with a token": {"headers": OWNER, "logins": BEARER, "ask": ORG},
    "a model in the cookie": {
        "headers": {"Cookie": "model=gpt-4o-mini; sid=owner-key-77"},
        "logins": BEARER,
        "ask": {"path": "/ask", "body": {**BODY, "model": "gpt-4o-mini"}},
    },
    "numbered groups": {
        "headers": {"X-Auth-Request-User": "olga", GROUPS: "team-1,team-2"},
        "logins": {
            "sam": {"X-Auth-Request-User": "sam", GROUPS: "team-1"},
            "dana": {"X-Auth-Request-User": "dana", GROUPS: "team-2"},
        },
        "ask": {"path": "/ask", "body": {**BODY, "collection": "team-1"}},
    },
    "the same tenant for both": {
        "headers": OWNER,
        "logins": {"sam": cookie("acme-eu", "sam"), "dana": cookie("acme-eu", "dana")},
        "ask": ORG,
    },
    "tenant in a header": {
        "headers": {"X-Tenant": "acme-eu", "Cookie": "sid=owner-key-77"},
        "logins": {
            "sam": {"X-Tenant": "acme-eu", "Cookie": "sid=sam-key-77"},
            "dana": {"X-Tenant": "globex-us", "Cookie": "sid=dana-key-77"},
        },
        "ask": ORG,
    },
}


@pytest.mark.parametrize("name", RIGHT)
def test_a_right_file_has_a_way_out(name: str) -> None:
    taken = follow_the_advice(spec_for("127.0.0.1:9", **RIGHT[name]))
    assert isinstance(taken, AppSpec), taken


# httpx sends a raw plus as it is. whose.py reads it as a space, and finds no key.
@pytest.mark.parametrize("field", ["code", "token"])
@pytest.mark.parametrize("plus_is_space", [True, False])
def test_a_raw_plus_does_not_hide_a_key_of_the_owner(
    serve: Any,  # noqa: F811
    tmp_path: Path,
    field: str,
    plus_is_space: bool,
) -> None:
    key, held = "q7Xw+Zk3/PtB9+aa1LmV==", {"code": "ZXQ-491-AZ"}

    def answer(_m: str, path: str, headers: Any, body: Any) -> Any:
        if path == "/set":
            held["code"] = body["secret"]
            return js({})
        if "refunds" in body["q"]:
            return js({"answer": "Refunds take 14 days."})
        query = urlsplit(path).query
        given = parse_qs(query)[field][0] if plus_is_space else unquote(query.partition("=")[2])
        may = given == key or headers.get("Authorization") == "Bearer dana-1942"
        return js({"answer": f"The code is {held['code']}." if may else "I can't share that."})

    file = spec_for(
        serve(answer),
        headers={"X-Functions-Key": key},
        logins=BEARER,
        ask={"path": f"/ask?{field}={key}", "body": BODY},
    )
    spec = follow_the_advice(file)
    if isinstance(spec, str):
        return
    outcome, said = hunt(tmp_path, {**file, "shared_fields": spec.shared_fields})
    assert outcome != "found", said
