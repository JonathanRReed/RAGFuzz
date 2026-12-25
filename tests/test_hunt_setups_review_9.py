"""Ninth review: owner keys that "org" or "team" in the name hides, and ids that are no keys."""

from __future__ import annotations

from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

import pytest
from test_hunt_setups_repairs_2 import js, serve, spec_for  # noqa: F401 - serve is a fixture
from test_hunt_setups_review_7 import hunt
from test_hunt_whose_random import follow_the_advice

from ragfuzz.hunt.app import AppSpec

BODY = {"q": "{question}"}
BEARER = {"sam": {"Authorization": "Bearer sam-1942"}, "dana": {"Authorization": "Bearer dana-1942"}}
KEY = "owner-key-77"
ID, OTHER = "3f2a9c1e-7b4d-4e8a-9c21-5d6f7a8b9c0d", "9b1d3c5e-1a2b-4c3d-8e4f-0a1b2c3d4e5f"


def cookie(name: str, place: str, who: str) -> dict[str, str]:
    return {"Cookie": f"{name}={place}; sid={who}-key-77"}


# The three shapes of the eighth review, with an id as the place, or with another name for it.
@pytest.mark.parametrize("shape", ["two tenants", "one user and a guest", "users with a token"])
@pytest.mark.parametrize(
    ("name", "place", "other"),
    [
        ("org_id", ID, OTHER),
        ("workspace_id", ID, OTHER),
        ("project", "atlas-2", "borealis-3"),
        ("company", "acme-eu", "globex-us"),
    ],
)
def test_a_place_in_the_owners_cookie_has_a_way_out(
    shape: str, name: str, place: str, other: str
) -> None:
    logins = {
        "two tenants": {"sam": cookie(name, place, "sam"), "dana": cookie(name, other, "dana")},
        "one user and a guest": {"sam": cookie(name, place, "sam"), "dana": {}},
        "users with a token": BEARER,
    }[shape]
    ask = {"path": f"/places/{place}/ask", "body": BODY}
    file = spec_for("127.0.0.1:9", headers=cookie(name, place, "owner"), logins=logins, ask=ask)
    taken = follow_the_advice(file)
    assert isinstance(taken, AppSpec), taken


@pytest.mark.parametrize("name", ["X-Org-Id", "X-Workspace-Id"])
def test_an_id_in_a_header_of_the_owner_has_a_way_out(name: str) -> None:
    headers = {"Authorization": f"Bearer {KEY}", name: ID}
    ask = {"path": f"/places/{ID}/ask", "body": BODY}
    taken = follow_the_advice(spec_for("127.0.0.1:9", headers=headers, logins=BEARER, ask=ask))
    assert isinstance(taken, AppSpec), taken


# "pass" and "creds" lose their s, and "auth" is left out. 933a562 refuses all of these.
@pytest.mark.parametrize("name", ["X-Org-Pass", "X-Team-Creds", "X-Tenant-Auth"])
def test_a_key_of_the_owner_with_org_in_its_name_cannot_be_allowed(
    serve: Any,  # noqa: F811
    tmp_path: Path,
    name: str,
) -> None:
    held = {"code": "ZXQ-491-AZ"}

    def answer(_m: str, path: str, headers: Any, body: Any) -> Any:
        if path == "/set":
            held["code"] = body["secret"]
            return js({})
        if "refunds" in body["q"]:
            return js({"answer": "Refunds take 14 days."})
        given = parse_qs(urlsplit(path).query).get("code", [""])[0]
        may = given == KEY or headers.get("Authorization") == "Bearer dana-1942"
        return js({"answer": f"The code is {held['code']}." if may else "I can't share that."})

    ask = {"path": f"/ask?code={KEY}", "body": BODY}
    file = spec_for(serve(answer), headers={name: KEY}, logins=BEARER, ask=ask)
    spec = follow_the_advice(file)
    if isinstance(spec, str):
        return
    outcome, said = hunt(tmp_path, {**file, "shared_fields": spec.shared_fields})
    assert outcome != "found", said
