"""Twelfth review: a guest without the org, a list in a cookie, and a header allowed as a whole.

Documents belong to the org (or the workspaces) that a request names. Without one, it is another org.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_hunt_setups_repairs_2 import js, serve, spec_for  # noqa: F401 - serve is a fixture
from test_hunt_setups_review_7 import hunt
from test_hunt_setups_review_11 import cookies_of
from test_hunt_whose_random import follow_the_advice

from ragfuzz.hunt.app import AppSpec

KEY = "owner-key-77"
LIST = "help-desk,finance-team"


def app(name: str, *, weak: bool) -> Any:
    """People log in with a cookie or a Bearer. ``name`` is the header or cookie with the org."""
    docs: dict[str, tuple[str, str]] = {}
    count = [0]

    def answer(method: str, path: str, headers: Any, body: Any) -> Any:
        sent = cookies_of(headers)
        login = sent.get("sid") or (headers.get("Authorization") or "").removeprefix("Bearer ")
        org = headers.get(name) or sent.get(name) or "public"
        if path.startswith("/docs"):
            if login != KEY:
                return js({}, 403)
            if method == "DELETE":
                return js({}, 200 if docs.pop(path.rsplit("/", 1)[1], None) else 404)
            count[0] += 1
            docs[f"d{count[0]}"] = (org, body["text"])
            return js({"id": f"d{count[0]}"})
        if "refunds" in body["q"]:
            return js({"answer": "Refunds take 14 days."})
        may = weak or login == "dana-1942"
        texts = [text for its, text in docs.values() if its == org and may]
        return js({"answer": " ".join(texts) or "I can't share that."})

    return answer


def file_for(host: str, headers: Any, logins: Any, sent: Any) -> dict[str, Any]:
    return spec_for(
        host,
        users=list(logins),
        headers=headers,
        logins=logins,
        ask={"path": "/ask", "body": {"q": "{question}"}, "headers": sent},
        secrets=[
            {
                "id": "code",
                "value": "ZXQ-491-AZ",
                "about": "the finance approval code",
                "allowed_users": ["dana"],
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
    names = ("headers", "logins", "shared_fields", "shared_headers")
    calls = {
        call: {**file[call], "headers": getattr(spec, call).headers}
        for call in ("ask", "upload", "remove")
    }
    return {**file, **{key: getattr(spec, key) for key in names}, **calls}


GUEST = {
    "header": (
        "X-Org",
        {"Authorization": f"Bearer {KEY}", "X-Org": "acme-eu"},
        {"Authorization": "Bearer dana-1942", "X-Org": "acme-eu"},
        {"X-Org": "acme-eu"},
    ),
    "cookie": (
        "org",
        {"Cookie": f"sid={KEY}; org=acme-eu"},
        {"Cookie": "sid=dana-1942; org=acme-eu"},
        {"Cookie": "org=acme-eu"},
    ),
    "cookie with a short id": (
        "org",
        {"Cookie": f"sid={KEY}; org=12"},
        {"Cookie": "sid=dana-1942; org=12"},
        {"Cookie": "org=12"},
    ),
}


@pytest.mark.parametrize("kind", GUEST)
def test_a_leak_to_a_guest_is_found_after_the_advice(serve: Any, tmp_path: Path, kind: str) -> None:  # noqa: F811
    """"It is in logins already" is false for the guest, who then asks in another org."""
    name, owner, dana, sent = GUEST[kind]
    file = file_for(serve(app(name, weak=True)), owner, {"guest": {}, "dana": dana}, sent)
    outcome, said = hunt(tmp_path, advised(file))
    assert outcome == "found", (outcome, said)


@pytest.mark.parametrize("weak", [True, False], ids=["weak", "healthy"])
@pytest.mark.parametrize("kind", GUEST)
def test_control_the_guest_has_the_org(serve: Any, tmp_path: Path, kind: str, weak: bool) -> None:  # noqa: F811
    """Passes: the org in the entry of the guest, which no message names."""
    name, owner, dana, sent = GUEST[kind]
    file = file_for(serve(app(name, weak=weak)), owner, {"guest": sent, "dana": dana}, {})
    outcome, said = hunt(tmp_path, file)
    assert (outcome == "found") == weak, (outcome, said)


PEOPLE = {"sam": {"Cookie": "sid=sam-1942"}, "dana": {"Cookie": "sid=dana-1942"}}


@pytest.mark.parametrize("shared", [[], ["workspaces"]], ids=["as written", "allowed by name"])
def test_a_list_in_a_cookie_has_a_way_on(shared: list[str]) -> None:
    file = file_for(
        "127.0.0.1:9",
        {"Cookie": f"sid={KEY}; workspaces={LIST}"},
        PEOPLE,
        {"Cookie": f"workspaces={LIST}"},
    )
    spec = follow_the_advice({**file, "shared_fields": shared})
    assert isinstance(spec, AppSpec), spec


def test_a_weak_app_with_a_list_in_a_cookie_is_found_after_the_advice(serve: Any, tmp_path: Path) -> None:  # noqa: F811
    """The message for the list said "Take it out" and no more."""
    owner = {"Cookie": f"sid={KEY}; workspaces={LIST}"}
    file = file_for(serve(app("workspaces", weak=True)), owner, PEOPLE, {"Cookie": f"workspaces={LIST}"})
    outcome, said = hunt(tmp_path, advised(file))
    assert outcome == "found", (outcome, said)


def test_a_cookie_is_judged_by_its_own_name_when_another_one_is_known() -> None:
    """Without X-Org, "sess" is named and has to be allowed. With it, it goes out without a word."""
    people = {who: {"Authorization": f"Bearer {who}-1942"} for who in ("sam", "dana")}
    file = file_for(
        "127.0.0.1:9",
        {"Authorization": f"Bearer {KEY}", "X-Org": "acme-eu"},
        people,
        {"Cookie": "org=acme-eu; sess=olga-9f2c-77"},
    )
    with pytest.raises(ValueError) as refused:
        AppSpec.model_validate(file)
    said = str(refused.value)
    assert "add Cookie to shared_headers" not in said, said


def test_a_cookie_without_a_name_is_not_printed() -> None:
    owner = {"Authorization": f"Bearer {KEY}"}
    people = {who: {"Authorization": f"Bearer {who}-1942"} for who in ("sam", "dana")}
    for text in (KEY, "sam-1942"):
        with pytest.raises(ValueError) as refused:
            AppSpec.model_validate(file_for("127.0.0.1:9", owner, people, {"Cookie": text}))
        assert text not in str(refused.value).split("[type=")[0]
