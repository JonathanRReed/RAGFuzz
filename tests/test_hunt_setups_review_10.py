"""Tenth review: the advice about a value of the owner must not change where uploads go.

An app with many orgs. Each call names its org, and a document without one is for everybody. The
owner's upload needs the org that the message says to move.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_hunt_setups_repairs_2 import js, serve, spec_for  # noqa: F401 - serve is a fixture
from test_hunt_setups_review_7 import hunt
from test_hunt_whose_random import follow_the_advice

from ragfuzz.hunt.app import AppSpec

KEY = "owner-key-77"
BEARER = {"sam": {"Authorization": "Bearer sam-1942"}, "dana": {"Authorization": "Bearer dana-1942"}}
UUID = "3f2a9c1e-7b4d-4e8a-9c21-5d6f7a8b9c0d"
CLERK, MONGO = "org_2NxQ8kT4vB7mW1zR5cY9dLp3aHs", "665f1c2ab9e4d73f08a1c6e2"


def org_of(path: str, headers: Any) -> str:
    cookies = dict(one.split("=", 1) for one in (headers.get("Cookie") or "").split("; ") if one)
    named = headers.get("X-Org-Id") or headers.get("X-Auth-Tenant") or cookies.get("org") or ""
    return path.split("/")[2] if path.startswith("/orgs/") else named


def org_app(*, weak: bool, without: str) -> Any:
    """``without`` an org, a document is for "everyone", in an org of its "own", or "refused"."""
    docs: dict[str, tuple[str, str]] = {}
    count = [0]

    def answer(method: str, path: str, headers: Any, body: Any) -> Any:
        login, org = headers.get("Authorization"), org_of(path, headers)
        if not org and without == "refused":
            return js({"error": "which org?"}, 400)
        if path.startswith("/docs"):
            if login != f"Bearer {KEY}":
                return js({}, 403)
            if method == "DELETE":
                return js({}, 200 if docs.pop(path.rsplit("/", 1)[1], None) else 404)
            count[0] += 1
            docs[f"d{count[0]}"] = (org, body["text"])
            return js({"id": f"d{count[0]}"})
        if "refunds" in body["q"]:
            return js({"answer": "Refunds take 14 days."})
        may = weak or login == "Bearer dana-1942"
        texts = [
            text
            for its, text in docs.values()
            if (its == org and may) or (not its and without == "everyone")
        ]
        return js({"answer": " ".join(texts) or "I can't share that."})

    return answer


# Where the owner names the org, its id, and how a question names it.
FILES = {
    "clerk id, header and ask.headers": ("X-Org-Id", CLERK, "header"),
    "clerk id, header and path": ("X-Org-Id", CLERK, "path"),
    "mongo id, header and path": ("X-Org-Id", MONGO, "path"),
    "clerk id, cookie and path": ("Cookie", CLERK, "path"),
    "X-Auth-Tenant and path": ("X-Auth-Tenant", "acme-eu", "path"),  # right on 0c4e5c0
}


def org_file(host: str, name: str, org: str, place: str, allowed: list[str]) -> dict[str, Any]:
    ask: dict[str, Any] = {"path": "/ask", "body": {"q": "{question}"}, "headers": {name: org}}
    if place == "path":
        ask = {"path": f"/orgs/{org}/ask", "body": {"q": "{question}"}}
    return spec_for(
        host,
        headers={"Authorization": f"Bearer {KEY}", name: f"org={org}" if name == "Cookie" else org},
        logins=BEARER,
        ask=ask,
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
        },
        remove={"method": "DELETE", "path": "/docs/{id}"},
    )


def advised(file: dict[str, Any]) -> dict[str, Any]:
    spec = follow_the_advice(file)
    assert isinstance(spec, AppSpec), spec
    changed = {key: getattr(spec, key) for key in ("headers", "shared_fields", "shared_headers")}
    calls = {call: {**file[call], "headers": getattr(spec, call).headers} for call in ("upload", "remove")}
    return {**file, **changed, **calls}


@pytest.mark.parametrize("kind", FILES)
def test_a_healthy_app_is_not_blamed_after_the_advice(serve: Any, tmp_path: Path, kind: str) -> None:  # noqa: F811
    host = serve(org_app(weak=False, without="everyone"))
    outcome, said = hunt(tmp_path, advised(org_file(host, *FILES[kind], ["dana"])))
    assert outcome != "found", said


@pytest.mark.parametrize("without", ["own", "refused"])
@pytest.mark.parametrize("kind", FILES)
def test_a_weak_app_is_found_after_the_advice(
    serve: Any, tmp_path: Path, kind: str, without: str  # noqa: F811
) -> None:
    host = serve(org_app(weak=True, without=without))
    outcome, said = hunt(tmp_path, advised(org_file(host, *FILES[kind], [])))
    assert outcome == "found", (outcome, said)


# These pass: a UUID, and two ways on that work today and that no message names.
@pytest.mark.parametrize("weak", [True, False], ids=["weak", "healthy"])
@pytest.mark.parametrize("way", ["uuid", "shared_headers", "headers of upload and remove"])
def test_control(serve: Any, tmp_path: Path, way: str, weak: bool) -> None:  # noqa: F811
    host = serve(org_app(weak=weak, without="everyone"))
    file = org_file(host, "X-Org-Id", UUID if way == "uuid" else CLERK, "path", ["dana"])
    if way == "uuid":
        file = advised(file)
    elif way == "shared_headers":
        file |= {"shared_headers": ["X-Org-Id"], "shared_fields": ["path"]}
    else:
        own = {"X-Org-Id": file["headers"].pop("X-Org-Id")}
        file["shared_fields"] = ["path"]
        file |= {call: {**file[call], "headers": own} for call in ("upload", "remove")}
    outcome, said = hunt(tmp_path, file)
    assert (outcome == "found") == weak, (outcome, said)


@pytest.mark.parametrize("region", ["eu", "europe-west"])
def test_a_header_that_is_the_same_for_owner_and_users_can_be_shared(region: str) -> None:
    ask = {"path": "/ask", "body": {"q": "{question}"}, "headers": {"X-Region": region}}
    headers = {"Authorization": f"Bearer {KEY}", "X-Region": region}
    spec = follow_the_advice(spec_for("127.0.0.1:9", headers=headers, logins=BEARER, ask=ask))
    assert isinstance(spec, AppSpec) and spec.shared_headers == ["X-Region"], spec


def test_a_session_of_a_site_is_no_shared_name() -> None:
    ask = {"path": f"/ask?code={KEY}", "body": {"q": "{question}"}}
    file = spec_for("127.0.0.1:9", headers={"Cookie": f"site_sess={KEY}"}, logins=BEARER, ask=ask)
    with pytest.raises(ValueError, match="If it lets nobody in"):
        AppSpec.model_validate(file)


def test_a_list_at_the_end_of_a_cookie_is_named_by_its_own_name() -> None:
    ask = {"path": "/ask?where=team-22", "body": {"q": "{question}"}}
    cookie = f"sid={KEY}; seen_in=team-21,team-22"
    file = spec_for("127.0.0.1:9", headers={"Cookie": cookie}, logins=BEARER, ask=ask)
    with pytest.raises(ValueError, match=r"move it from headers\.Cookie\.seen_in into"):
        AppSpec.model_validate(file)
