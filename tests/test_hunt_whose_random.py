"""Random app files with logins: follow the advice, send, and look at what really goes out."""

from __future__ import annotations

import asyncio
import base64
import random
import re
from typing import Any
from urllib.parse import unquote

import httpx
import pytest
from test_hunt_setups_repairs_2 import spec_for

from ragfuzz.hunt.app import App, AppSpec

KEY = "olga-key-7731"  # nobody but the owner may ever send it


def basic(user: str, key: str) -> str:
    return base64.b64encode(f"{user}:{key}".encode()).decode()


BASIC = basic("olga", KEY)
# How the owner can be known. {} is somebody's own value, and the owner's key for the owner.
WAYS = {
    "Authorization": ["Bearer {}", "Token {}", "SSWS {}", "{}", "Basic {}"],
    "Cookie": ["sid={}", "PHPSESSID={}; theme=dark", "theme=dark; remember_me={}; lang=en"],
    "X-Api-Key": ["{}"],
    "X-Auth-Request-Groups": ["{},help-desk"],
}
NAMES = {"X-User": "olga", "X-Tenant": "acme-eu", "X-Region": "eu", "X-Caller": "olga-key"}
VALUES = [KEY, f"Bearer {KEY}", "olga", "olga-key", "acme-eu", "eu", "dark", "help-desk", "7"]
FIELDS = ["token", "collection", "user_id", "sid", "note"]
HEADERS = ["Authorization", "Cookie", "X-Token", "X-Caller", "X-Region", "X-Api-Key"]


def random_file(rng: random.Random) -> dict[str, Any]:
    ways = {name: rng.choice(WAYS[name]) for name in rng.sample(list(WAYS), rng.randint(1, 2))}

    def login(user: str, key: str) -> dict[str, str]:
        return {n: w.format(basic(user, key) if "Basic" in w else key) for n, w in ways.items()}

    also = {name: NAMES[name] for name in rng.sample(list(NAMES), rng.randint(0, 2))}
    both = [*login("olga", KEY).items(), *also.items()]
    rng.shuffle(both)
    shared = also if rng.random() < 0.3 else {}
    logins = {
        user: {**login(user, f"{user}-key-1942"), **shared} for user in ("sam", "dana")
    }
    if rng.random() < 0.2:
        logins["dana"] = {}
    ask: dict[str, Any] = {"path": "/ask", "body": {"q": "{question}"}, "headers": {}}
    values = [*VALUES, *([BASIC] if "Basic {}" in ways.values() else [])]
    for _ in range(rng.randint(1, 2)):
        value, name = rng.choice(values), rng.choice(FIELDS)
        match rng.choice(["body", "query", "step", "header", "cookie", "filled in"]):
            case "body":
                ask["body"][name] = value
            case "query":
                ask["path"] += f"{'&' if '?' in ask['path'] else '?'}{name}={value.replace(' ', '%20')}"
            case "step":
                ask["path"] = f"/{value.replace(' ', '%20')}{ask['path']}"
            case "header":
                ask["headers"][rng.choice(HEADERS)] = value
            case "cookie":
                ask["headers"]["Cookie"] = f"{name}={value}; chat={{session}}"
            case "filled in":
                ask["headers"][rng.choice(HEADERS)] = rng.choice(["{user}", "sid={session}"])
    return spec_for("127.0.0.1:9", headers=dict(both), logins=logins, ask=ask)


def follow_the_advice(file: dict[str, Any]) -> AppSpec | None:
    for _ in range(6):
        try:
            return AppSpec.model_validate(file)
        except ValueError as error:
            said = str(error).split("[type=")[0]
        way = re.search(r"add ([\w.-]+) to (shared_\w+)", said)
        if not way:
            return None
        file = {**file, way.group(2): [*file.get(way.group(2), []), way.group(1)]}
    raise AssertionError(f"the advice never ends: {said}")


def sent_by(spec: AppSpec, user: str) -> httpx.Request:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"answer": "14 days"})

    async def go() -> None:
        app = App(spec, transport=httpx.MockTransport(handler))
        await app.ask("How long do refunds take?", user=user, session="s-1")
        await app.close()

    asyncio.run(go())
    return seen[0]


@pytest.mark.parametrize("part", range(4))
def test_no_key_of_the_owner_goes_out_and_no_login_gets_lost(part: int) -> None:
    taken = 0
    for seed in range(part * 400, part * 400 + 400):
        file = random_file(random.Random(seed))
        if not (spec := follow_the_advice(file)):
            continue
        taken += 1
        for user, login in spec.logins.items():
            request = sent_by(spec, user)
            out = f"{unquote(str(request.url))} {request.headers.raw} {request.content.decode()}"
            assert KEY not in out and BASIC not in out, (seed, file, out)
            for name, value in login.items():
                got = request.headers.get(name, "")
                pieces = value.split("; ") if name == "Cookie" else [value]
                assert all(piece in got for piece in pieces), (seed, name, value, got, file)
    assert taken > 40, taken
