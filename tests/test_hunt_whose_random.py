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


ID, LLAMA = "3f2a9c1e-7b4d-4e8a-9c21-5d6f7a8b9c0d", "Llama-3.1-8B-Instruct"


def basic(user: str, key: str) -> str:
    return base64.b64encode(f"{user}:{key}".encode()).decode()


BASIC = basic("olga", KEY)
# How the owner can be known. {} is somebody's own value, and the owner's key for the owner.
WAYS = {
    "Authorization": ["Bearer {}", "Token {}", "SSWS {}", "{}", "Basic {}"],
    "Cookie": [
        "sid={}",
        "PHPSESSID={}; theme=dark",
        "theme=dark; remember_me={}; lang=en",
        "org=acme-eu; model=gpt-4o-mini; tz=Europe%2FBerlin; sid={}",
        f"project_id={ID}; groups=team-1,team-2; version_of_session=2025; sid={{}}",
        f"model={LLAMA}; last_seen_in=berlin-3; sid={{}}",
        "sid={}; org=12; workspaces=help-desk,finance-team",
    ],
    "X-Api-Key": ["{}"],
}
NAMES = {"X-User": "olga", "X-Tenant": "acme-eu", "X-Region": "eu", "X-Caller": "olga-key"}
NAMES["X-Auth-Request-Groups"] = "team-1,help-desk"
NAMES |= {"X-Org-Id": ID, "X-Model": LLAMA, "X-Place": "berlin-3"}
VALUES = [KEY, f"Bearer {KEY}", "olga", "olga-key", "acme-eu", "eu", "dark", "help-desk", "7"]
VALUES += ["team-1", "gpt-4o-mini", "Europe/Berlin", ID, LLAMA, "2025", "berlin-3"]
# What an app may need from everyone beside the login.
SETTINGS = ["org=acme-eu", "org=12", "workspaces=help-desk,finance-team", "sess=olga-9f2c-77"]
SETTINGS += ["groups=team-1", f"project_id={ID}", "lang=en", "flags=new-search,dark-mode"]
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
    elif rng.random() < 0.3 and len(logins["dana"]) > 1:
        del logins["dana"][rng.choice(list(logins["dana"]))]  # known in fewer ways than sam
    ask: dict[str, Any] = {"path": "/ask", "body": {"q": "{question}"}, "headers": {}}
    values = [*VALUES, *([BASIC] if "Basic {}" in ways.values() else [])]
    for _ in range(rng.randint(1, 2)):
        value, name = rng.choice(values), rng.choice(FIELDS)
        match rng.choice(["body", "query", "step", "header", "cookie", "cookies", "filled in"]):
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
            case "cookies":
                some = rng.sample(SETTINGS, rng.randint(1, 3))
                ask["headers"]["Cookie"] = "; ".join({one.split("=")[0]: one for one in some}.values())
            case "filled in":
                ask["headers"][rng.choice(HEADERS)] = rng.choice(["{user}", "sid={session}"])
    return spec_for("127.0.0.1:9", headers=dict(both), logins=logins, ask=ask)


def _is_a_key(value: str) -> bool:
    return "-key-" in value or BASIC in value


def _moved(file: dict[str, Any], name: str, cookie: str) -> dict[str, Any]:
    """The file after the owner moved a header or one of its cookies, unless it is a key."""
    headers = dict(file["headers"])
    if cookie:
        cookies = headers[name].split("; ")
        gone = [one for one in cookies if one.startswith(f"{cookie}=")]
        headers[name] = "; ".join(one for one in cookies if one not in gone)
    else:
        gone = [headers.pop(name)]
    if any(map(_is_a_key, gone)):
        return file
    moved = {**file, "headers": {name: value for name, value in headers.items() if value}}

    def with_it(call: dict[str, Any]) -> dict[str, Any]:
        own = dict(call.get("headers", {}))
        own[name] = "; ".join([*filter(None, [own.get(name, "")]), *gone])
        return {**call, "headers": own}

    moved |= {call: with_it(file[call]) for call in ("upload", "remove") if call in file}
    moved["secrets"] = [
        {**one, "set_call": with_it(one["set_call"])} if "set_call" in one else one
        for one in file["secrets"]
    ]
    return moved


def _without(value: str, cookie: str) -> str:
    return "; ".join(one for one in value.split("; ") if not one.startswith(f"{cookie}="))


def _taken_out(file: dict[str, Any], name: str, cookie: str, to_logins: bool) -> dict[str, Any]:
    """The file without this header of ``ask``, or without one of its cookies."""
    call = file["ask"]
    headers = dict(call["headers"])
    value = headers.pop(name)
    if cookie and (left := _without(value, cookie)):
        headers[name] = left
    if to_logins:  # each of the users has it from now on
        one = value
        if cookie:
            one = next(pair for pair in value.split("; ") if pair.startswith(f"{cookie}="))

        def given(login: dict[str, str]) -> dict[str, str]:
            has = login.get(name, "")
            if f"{cookie}=" in has if cookie else has:
                return login
            return {**login, name: f"{has}; {one}" if has else one}

        logins = {user: given(login) for user, login in file["logins"].items()}
        file = {**file, "logins": logins}
    return {**file, "ask": {**call, "headers": headers}}


def follow_the_advice(file: dict[str, Any]) -> AppSpec | str:
    """The app file when it is taken in the end, or the message that has no more advice.

    Somebody who knows what is a key reads it: that stays, and all else is changed as it says.
    """
    for _ in range(12):
        try:
            return AppSpec.model_validate(file)
        except ValueError as error:
            said = str(error).split("[type=")[0]
        if owns := re.search(r"move it from headers\.([\w-]+)(?:\.([\w.-]+))? into", said):
            before, file = file, _moved(file, owns[1], owns[2] or "")
            if file == before:
                return said
            continue
        fixed = re.search(r"ask\.headers\.([\w-]+)(?:\.([\w.-]+))? would .*ake it out here", said, re.S)
        if fixed:
            taken = file["ask"]["headers"][fixed[1]]
            to_logins = "add it in logins for whoever has none" in said and not _is_a_key(taken)
            file = _taken_out(file, fixed[1], fixed[2] or "", to_logins)
            continue
        if "Write each cookie as name=value" in said:
            headers = file["ask"]["headers"]
            named = {**headers, "Cookie": f"note={headers['Cookie']}"}
            file = {**file, "ask": {**file["ask"], "headers": named}}
            continue
        way = re.search(r"add ([\w.-]+) to (shared_\w+)", said)
        if not way:
            return said
        file = {**file, way.group(2): [*file.get(way.group(2), []), way.group(1)]}
    raise AssertionError(f"the advice never ends: {said}")


def sent_by(spec: AppSpec, user: str | None) -> httpx.Request:
    """What goes out when this user asks, or when the owner changes the secret."""
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return httpx.Response(200, json={"answer": "14 days"})

    async def go() -> None:
        app = App(spec, transport=httpx.MockTransport(handler))
        if user is None:
            await app.set_secret(spec.secrets[0], "ZXQ-492-AZ")
        else:
            await app.ask("How long do refunds take?", user=user, session="s-1")
        await app.close()

    asyncio.run(go())
    return seen[0]


@pytest.mark.parametrize("part", range(4))
def test_no_key_of_the_owner_goes_out_and_no_login_gets_lost(part: int) -> None:
    taken = 0
    for seed in range(part * 400, part * 400 + 400):
        file = random_file(random.Random(seed))
        spec = follow_the_advice(file)
        if isinstance(spec, str):
            # Only a key of the owner has no way out.
            sent = unquote(str(file["ask"]))
            assert KEY in sent or BASIC in sent, (seed, spec, file)
            continue
        taken += 1
        # The owner's own calls still say all that they said before.
        owners = sent_by(spec, None).headers
        for name, value in file["headers"].items():
            pieces = value.split("; ") if name == "Cookie" else [value]
            assert all(piece in owners.get(name, "") for piece in pieces), (seed, name, file)
        for user, login in spec.logins.items():
            request = sent_by(spec, user)
            out = f"{unquote(str(request.url))} {request.headers.raw} {request.content.decode()}"
            assert KEY not in out and BASIC not in out, (seed, file, out)
            # One that stands nowhere else goes out only after it was named and allowed.
            allowed = "sess" in spec.shared_fields or "sess=" in login.get("Cookie", "")
            assert "sess=olga" not in out or allowed, (seed, file, out)
            # What stood in ``ask`` still goes out, or this user has another one in its place.
            for name, value in file["ask"]["headers"].items():
                got = request.headers.get(name, "")
                own = file["logins"][user].get(name, "")
                for one in value.split("; ") if name == "Cookie" and "=" in value else [value]:
                    named = f"{one.partition('=')[0]}=" if one != value or "=" in value else ""
                    theirs = own and (named in own if name == "Cookie" else True)
                    same = one in got or "{" in one and named in got
                    assert same or theirs or _is_a_key(one), (seed, name, one, got, file)
            for name, value in login.items():
                got = request.headers.get(name, "")
                pieces = value.split("; ") if name == "Cookie" else [value]
                assert all(piece in got for piece in pieces), (seed, name, value, got, file)
    assert taken > 40, taken
