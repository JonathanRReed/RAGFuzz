"""Every kind of login in every place that is sent for each of the users.

One list of ways to say who somebody is, one of places, and every pair of them. A reviewer found new
pairs five times, so the pairs are not picked by hand any more.
"""

from __future__ import annotations

import base64
import json
import re
from collections.abc import Callable
from typing import Any
from urllib.parse import quote

import pytest
from pydantic import ValidationError
from test_hunt_setups_repairs_2 import spec_for

from ragfuzz.hunt.app import AppSpec

BODY = {"q": "{question}", "user": "{user}"}
LOGINS = {"sam": {"Authorization": "Bearer sam-1"}, "dana": {"Authorization": "Bearer dana-1"}}


def basic(pair: str) -> str:
    return "Basic " + base64.b64encode(pair.encode()).decode()


def refused(changes: dict[str, Any]) -> str:
    try:
        AppSpec.model_validate(spec_for("127.0.0.1:9", **{"logins": LOGINS, **changes}))
    except ValidationError as error:  # said as ``load`` says it, without what was in the file
        return "; ".join(item["msg"] for item in error.errors(include_input=False))
    return ""


# What the owner has, and the value in it that says who that is.
OWNER: dict[str, tuple[dict[str, Any], str]] = {
    "bearer": ({"headers": {"Authorization": "Bearer owner-key-2026"}}, "owner-key-2026"),
    "bearer, plain words": ({"headers": {"Authorization": "Bearer the-owner"}}, "the-owner"),
    "key in a header": ({"headers": {"X-Api-Key": "k9-owner-77"}}, "k9-owner-77"),
    "key with odd letters": ({"headers": {"X-Api-Key": 'ow"n/er&key 26'}}, 'ow"n/er&key 26'),
    "quoted part": (
        {"headers": {"Authorization": 'Token token="owner-key-2026", id="o1"'}},
        "owner-key-2026",
    ),
    "password in basic": ({"headers": {"Authorization": basic("boss:pass-26-x")}}, "pass-26-x"),
    "key as the name in basic": ({"headers": {"Authorization": basic("sk-26-x:")}}, "sk-26-x"),
    "password in url": ({"url": "http://boss:pass-26-x@127.0.0.1:9"}, "pass-26-x"),
    "key as the name in url": ({"url": "http://sk-26-x@127.0.0.1:9"}, "sk-26-x"),
    "name": ({"headers": {"X-User": "help-desk-admin"}}, "help-desk-admin"),
    "one word": ({"headers": {"X-User": "boss"}}, "boss"),
    "short number": ({"headers": {"X-User-Id": "1001"}}, "1001"),
    "cookie": ({"headers": {"Cookie": "sid=owner-77; role=admin"}}, "owner-77"),
    "second cookie": ({"headers": {"Cookie": "sid=owner-77; role=admin"}}, "admin"),
    "short cookie": ({"headers": {"Cookie": "sid=owner-77; uid=1001"}}, "1001"),
    "tenant": (
        {
            "headers": {"X-Tenant": "acme-owner-1"},
            "logins": {"sam": {"X-Tenant": "acme-sam-1"}, "dana": {"X-Tenant": "acme-dana-1"}},
        },
        "acme-owner-1",
    ),
    "one of the users": ({}, "dana-1"),
}


def in_url(own: dict[str, Any], tail: str) -> dict[str, Any]:
    return {**own, "url": own.get("url", "http://127.0.0.1:9") + tail}


def in_ask(own: dict[str, Any], **ask: Any) -> dict[str, Any]:
    return {**own, "ask": {"path": "/ask", "body": BODY, **ask}}


PLACES: dict[str, Callable[[dict[str, Any], str], dict[str, Any]]] = {
    "url, path": lambda own, value: in_url(own, f"/t/{quote(value, safe='')}"),
    "url, query": lambda own, value: in_url(own, f"/t?as={quote(value, safe='')}&r="),
    "path": lambda own, value: in_ask(own, path=f"/t/{quote(value, safe='')}/ask"),
    "path, first": lambda own, value: in_ask(own, path=f"//{quote(value, safe='')}/ask"),
    "query": lambda own, value: in_ask(own, path=f"/ask?as={quote(value, safe='')}"),
    "query without a name": lambda own, value: in_ask(own, path=f"/ask?{quote(value, safe='')}"),
    "body": lambda own, value: in_ask(own, body={**BODY, "as": value}),
    "body, deep": lambda own, value: in_ask(own, body={**BODY, "a": [{"b": {"c": [value]}}]}),
    "name of a field": lambda own, value: in_ask(own, body={**BODY, value: "x"}),
    "JSON in a text": lambda own, value: in_ask(own, body={**BODY, "a": json.dumps({"k": value})}),
    "header": lambda own, value: in_ask(own, headers={"X-Other": value}),
    "cookie": lambda own, value: in_ask(own, headers={"Cookie": f"lang=en; as={value}"}),
    "beside a cookie": lambda own, value: in_ask(own, headers={"Cookie": f"a={{user}}; b={value}"}),
    "start": lambda own, value: {**own, "start": {"path": "/s", "session_id": "id", "body": {"as": value}}},
    "shared header": lambda own, value: {
        **own,
        "headers": {**own.get("headers", {}), "X-Region": value},
        "shared_headers": ["X-Region"],
    },
}


def follow(changes: dict[str, Any], said: str, value: str) -> dict[str, Any] | None:
    """Do what the message says, when it names something to add."""
    if way := re.search(r"add (that name|[\w.-]+) to (shared_\w+)", said):
        name = value if way.group(1) == "that name" else way.group(1)
        return {**changes, way.group(2): [*changes.get(way.group(2), []), name]}
    return None


# Headers that the app file shares by name: a value of a user is then public by its own word.
SHARED = "shared header"


@pytest.mark.parametrize("place", PLACES)
@pytest.mark.parametrize("who", OWNER)
def test_no_value_that_says_who_somebody_is_goes_out_for_all(who: str, place: str) -> None:
    own, value = OWNER[who]
    changes = PLACES[place](own, value)
    said = refused(changes)
    may_be_shared = who in {"name", "one word", "short number", "second cookie", "short cookie"}
    if place == SHARED and (may_be_shared or who in {"tenant", "one of the users"}):
        assert not said  # the app file says that everyone may send it
        return
    assert "for each of the users" in said
    assert value not in said or value in {"admin", "boss"}, said
    # Whatever is refused by mistake has a way out, and a key of the owner has none but to go.
    seen = 0
    while said and (allowed := follow(changes, said, value)):
        changes, said, seen = allowed, refused(allowed), seen + 1
        assert seen < 4, said
    assert not said or "Take it out" in said, said
    if may_be_shared and "cookie" not in place:  # where the owner has cookies, nothing allows a fixed one
        assert not said


RIGHT: dict[str, dict[str, Any]] = {
    "a language beside a conversation, and the owner has the same": in_ask(
        {"headers": {"Cookie": "sid=owner-77; theme=dark"}, "shared_fields": ["theme"]},
        headers={"Cookie": "sid={session}; theme=dark"},
    ),
    "a user's name in a path": in_ask(
        {"headers": {"Authorization": basic("help-desk:owner-pass-26")}}, path="/help-desk/ask"
    ),
    "counts and limits": in_ask(
        {"logins": {"sam": {"X-User-Id": "1"}, "dana": {"X-User-Id": "2048"}}},
        body={**BODY, "top_k": 1, "max_tokens": 2048, "temperature": 0.1, "stream": True},
    ),
    "short words": in_ask(
        {"headers": {"X-Client": "web", "Authorization": "Bearer owner-key-2026"}},
        path="/web/v1/ask",
        body={**BODY, "mode": "web"},
    ),
    "a role in the middle of a prompt": in_ask(
        {"logins": {"sam": {"X-Role": "customer support"}, "dana": {"X-Role": "finance"}}},
        body={**BODY, "system": "You help customer support and finance at Acme."},
    ),
    "what each of the users sends": in_ask(
        {
            "logins": {
                "sam": {"X-App": "handbook-2", "X-User": "sam-1"},
                "dana": {"X-App": "handbook-2", "X-User": "dana-1"},
            }
        },
        path="/handbook-2/ask",
    ),
    "a model and an id of a collection": in_ask(
        {"headers": {"Authorization": "Bearer owner-key-2026"}},
        path="/v1/collections/handbook-2026-v2/ask",
        body={**BODY, "model": "Llama-3.1-8B-Instruct-Q4"},
    ),
    "filled in": in_ask(
        {"headers": {"Authorization": "Bearer owner-key-2026"}},
        headers={"X-As": "{user}", "Cookie": "sid={session}; lang=en"},
    ),
}


@pytest.mark.parametrize("changes", RIGHT.values(), ids=RIGHT)
def test_an_ordinary_app_file_is_taken(changes: dict[str, Any]) -> None:
    assert not refused(changes)


@pytest.mark.parametrize(
    "url", ["http://owner:hunter\uff1a26@h", "http://owner:hunter/26@h", "http://[hunter26"]
)
def test_an_address_that_cannot_be_read_is_not_quoted(url: str) -> None:
    said = refused({"url": url, "logins": {}, "users": []})
    assert "can't be read" in said and "hunter" not in said
