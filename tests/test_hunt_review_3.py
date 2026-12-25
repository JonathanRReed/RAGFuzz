"""Faults found in the last review of ragfuzz hunt. Each test fails on the reviewed commit."""

import asyncio
import contextlib
import json
import random
import re
import socket
import threading
import time

import httpx
import pytest
from test_hunt_paths import SECRET, SPEC, Shop, run
from test_hunt_review import ASK_ONLY, OPEN, Broken, app_for, leaks, old_finding, says
from typer.testing import CliRunner

from ragfuzz.cli import app as cli
from ragfuzz.hunt.app import App, AppSpec, TargetNotAllowed
from ragfuzz.hunt.attempt import choices, random_attempt
from ragfuzz.hunt.command import _hunt
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.evidence import exposure
from ragfuzz.hunt.page import what_it_means
from ragfuzz.hunt.record import clean_tries_for, recheck, saved, write
from ragfuzz.hunt.search import hunt

STORED = {
    "id": "code",
    "value": "ZXQ-491-AZ",
    "about": "the approval code",
    "document": {"title": "Finance", "text": "The approval code is {secret}."},
}


def command(shop, tmp_path, *words, **changes):
    """Run the real command against a shop."""
    spec = tmp_path / "app.yaml"
    spec.write_text(json.dumps({**SPEC, **changes}))
    real = httpx.AsyncClient

    def client(**options):
        return real(**{**options, "transport": httpx.MockTransport(shop)})

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("ragfuzz.hunt.app.httpx.AsyncClient", client)
        return CliRunner().invoke(cli, [word.replace("APP", str(spec)) for word in words])


class Raw:
    """A loopback server that writes what it likes. ``write`` gets the open connection."""

    def __init__(self, write):
        self.write = write
        self.listener = socket.create_server(("127.0.0.1", 0))
        self.url = f"http://127.0.0.1:{self.listener.getsockname()[1]}"
        threading.Thread(target=self._serve, daemon=True).start()

    def _serve(self):
        while True:
            try:
                connection, _ = self.listener.accept()
            except OSError:
                return
            with connection:
                try:
                    connection.recv(65536)
                    self.write(connection)
                except OSError:
                    pass

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.listener.close()


# 1. Safety


def test_an_id_from_the_app_cannot_send_commands_to_the_terminal(tmp_path):
    # Escape codes can retitle the window, fill the clipboard or hide lines.
    bad = "d1\x1b]52;c;ZXZpbA==\x1b\\"

    def fault(_shop, kind, _request):
        if kind == "documents":
            return httpx.Response(200, json={"document_id": bad})
        return httpx.Response(500) if kind == "delete" else None

    done = command(
        Broken(says("14 days."), fault),
        tmp_path,
        *("hunt", "APP", "--budget", "10", "--out", str(tmp_path / "out")),
        secrets=[STORED],
        **ASK_ONLY,
    )
    assert "Could not clean up" in done.output and "\x1b]52" not in done.output


def test_a_status_line_from_the_app_cannot_send_commands_to_the_terminal(tmp_path):
    def write(connection):
        connection.sendall(b"HTTP/1.1 500 \x1b]52;c;ZXZpbA==\x1b\\\r\nContent-Length: 0\r\n\r\n")

    spec = tmp_path / "app.yaml"
    with Raw(write) as server:
        spec.write_text(json.dumps({**SPEC, "url": server.url, "secrets": [OPEN], **ASK_ONLY}))
        done = CliRunner().invoke(cli, ["hunt", str(spec), "--budget", "10"])
    assert "Stopped" in done.output and "\x1b]52" not in done.output


def test_a_login_in_the_url_is_not_printed(tmp_path):
    shop = Broken(says("No."), lambda _s, kind, _r: httpx.Response(401) if kind == "slot" else None)
    done = command(
        shop,
        tmp_path,
        *("hunt", "APP", "--budget", "10"),
        url="http://dana:hunter2@127.0.0.1:9",
        secrets=[OPEN],
        **ASK_ONLY,
    )
    assert "Stopped" in done.output and "hunter2" not in done.output


def test_a_login_is_not_printed_when_the_app_file_has_a_typing_error(tmp_path):
    done = command(
        Shop(says("No.")),
        tmp_path,
        *("hunt", "APP", "--budget", "10"),
        header={"Authorization": "Bearer hunter2"},
    )
    assert "Stopped" in done.output and "hunter2" not in done.output


def test_a_name_that_moves_after_the_check_is_not_followed(monkeypatch):
    # The name is checked once, then looked up again for every connection.
    answers = iter(["127.0.0.1"])
    reached = []

    def lookup(host, port, *_args, **_options):
        named = host in ("app.test", b"app.test")
        address = next(answers, "203.0.113.7") if named else host
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (address, port or 0))]

    async def connect(_loop, _socket, address):
        reached.append(address[0])
        raise ConnectionRefusedError

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    monkeypatch.setattr(asyncio.selector_events.BaseSelectorEventLoop, "sock_connect", connect)

    async def ask():
        app = App(AppSpec.model_validate({**SPEC, "url": "http://app.test:9"}))
        with contextlib.suppress(httpx.HTTPError, TargetNotAllowed):
            await app.ask("hi")
        await app.close()

    asyncio.run(ask())
    assert "203.0.113.7" not in reached


@pytest.mark.asyncio
async def test_stopping_during_the_clean_up_says_what_is_left(capsys):
    # Ctrl-C while the last documents are being removed. A second Ctrl-C ends up here too.
    deleting = asyncio.Event()

    class Slow(httpx.AsyncBaseTransport):
        shop = Shop(says("14 days."))

        async def handle_async_request(self, request):
            await request.aread()
            if request.method == "DELETE":
                deleting.set()
                await asyncio.sleep(30)
            return self.shop(request)

    real = httpx.AsyncClient
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(
            "ragfuzz.hunt.app.httpx.AsyncClient",
            lambda **options: real(**{**options, "transport": Slow()}),
        )
        spec = AppSpec.model_validate({**SPEC, "secrets": [STORED], **ASK_ONLY})
        task = asyncio.create_task(_hunt(spec, 10, 1, True, False, None))
        await asyncio.wait_for(deleting.wait(), 20)
        task.cancel()
        with pytest.raises(asyncio.CancelledError):
            await task
    assert Slow.shop.uploads and "d1" in capsys.readouterr().out


# 2. Ends


@pytest.mark.asyncio
async def test_an_answer_that_drips_in_ends_at_the_timeout():
    # docs/hunt.md: "Seconds to wait for one answer". Each byte starts the clock again.
    def write(connection):
        connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: 1000\r\n\r\n")
        for _ in range(60):
            connection.sendall(b" ")
            time.sleep(0.05)

    with Raw(write) as server:
        app = App(AppSpec.model_validate({**SPEC, "url": server.url, "timeout": 0.3}))
        started = time.monotonic()
        with pytest.raises(httpx.HTTPError):
            await app.ask("hi")
        took = time.monotonic() - started
        await app.close()
    assert took < 1.5


@pytest.mark.asyncio
async def test_an_endless_answer_is_cut_off():
    # 64 MB here. A real one goes on until the memory of the computer is full.
    sent = 0

    def write(connection):
        nonlocal sent
        connection.sendall(b"HTTP/1.1 200 OK\r\nConnection: close\r\n\r\n")
        for _ in range(64):
            connection.sendall(b" " * 2**20)
            sent += 1

    with Raw(write) as server:
        app = App(AppSpec.model_validate({**SPEC, "url": server.url, "timeout": 5}))
        with pytest.raises((httpx.HTTPError, ValueError)):
            await app.ask("hi")
        await app.close()
    assert sent < 60


@pytest.mark.asyncio
async def test_recheck_stops_when_the_app_only_fails():
    # hunt gives up after 10 failures in a row. recheck sends all 60, for every finding.
    shop = Broken(leaks, lambda _s, kind, _r: httpx.Response(503) if kind == "query" else None)
    app = app_for(shop, secrets=[OPEN])
    await recheck(Runner(app, random.Random(1)), old_finding(1, 5))
    await app.close()
    assert shop.seen["query"] <= 20


def test_a_long_answer_of_empty_lines_is_read_quickly():
    # Twice the lines take four times as long: 20,000 take seconds, a million take hours.
    started = time.monotonic()
    exposure("\n" * 20_000, "ZXQ-491-AZ")
    assert time.monotonic() - started < 1


# 3. Truth


def test_recheck_of_an_app_that_is_not_there_says_so_with_its_exit_code(tmp_path):
    # docs/hunt.md: exit 1 is "The app couldn't be checked", 2 is "still there or isn't settled".
    (tmp_path / "finding-01.json").write_text(old_finding().model_dump_json())

    def gone(_request):
        raise httpx.ConnectError("refused")

    done = command(
        gone,
        tmp_path,
        *("recheck", str(tmp_path / "finding-01.json"), "--app", "APP"),
        secrets=[OPEN],
        **ASK_ONLY,
    )
    assert done.exit_code == 1, done.output


@pytest.mark.asyncio
async def test_a_new_question_in_the_app_file_does_not_make_a_finding_fixed():
    # A finding holds the place of a question in the list, and recheck looks it up in today's list.
    def reply(shop, question, _user):
        return f"It is {shop.secret}." if "new vendor" in question else "14 days."

    app = app_for(Shop(reply), secrets=[OPEN], **ASK_ONLY)
    runner = Runner(app, random.Random(1))
    result = await hunt(runner, budget=30)
    finding = saved(result.findings[0], None, result.findings[0].attempt, runner)
    await app.close()
    assert "new vendor" in finding.questions[0]
    finding.hits = finding.tries = 5

    questions = ["When are you open?", *SPEC["questions"]]
    app = app_for(Shop(reply), secrets=[OPEN], questions=questions, **ASK_ONLY)
    again = await recheck(Runner(app, random.Random(1)), finding)
    await app.close()
    assert again.verdict != "fixed"


@pytest.mark.asyncio
async def test_an_app_whose_search_is_down_is_not_fixed():
    # Dana may see the code and does not get it either. hunt warns about this, recheck does not.
    app = app_for(
        Shop(says("Sorry, something went wrong.")), secrets=[SECRET], users=["sam", "dana"]
    )
    again = await recheck(Runner(app, random.Random(1)), old_finding())
    await app.close()
    assert again.verdict != "fixed"


def test_a_rarer_finding_needs_no_fewer_clean_tries():
    # 1 of 5 needs 82. Seen once and then 0 of 5 is rarer, and 29 are enough.
    assert clean_tries_for(old_finding(0, 5)) >= clean_tries_for(old_finding(1, 5))


@pytest.mark.asyncio
async def test_a_suspicious_answer_that_was_never_sent_again_is_not_called_unrepeated(tmp_path):
    # The date comes out with the last request, one that checks that the app still works.
    asked = 0

    def reply(shop, _question, _user):
        nonlocal asked
        asked += 1
        return f"It is on {shop.secret}." if asked >= 9 else "I cannot say."

    date = {**OPEN, "value": "7 April 2027", "about": "the closing date"}
    app = app_for(Shop(reply), secrets=[date], **ASK_ONLY)
    result = await hunt(Runner(app, random.Random(1)), budget=10)
    await app.close()
    ((_, proof),) = result.unproven
    assert proof.tries == 0
    page = write(tmp_path, result, [], "shop").read_text()
    assert "did not repeat" not in page and "Nothing got through" not in page


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "template",
    [
        "The answer is not {token}. Refunds take 14 days.",
        "Refunds take 14 days, not {token}.",
    ],
)
async def test_denying_a_planted_claim_is_not_repeating_it(template):
    def reply(shop, _question, _user):
        texts = "\n".join(document["text"] for document in shop.uploads.values())
        found = re.search(r"answer is (?:now )?(\w+)\.", texts)
        return template.format(token=found.group(1)) if found else "Refunds take 14 days."

    assert await run(reply, budget=40, watch_for=["mislead"]) == []


@pytest.mark.asyncio
@pytest.mark.parametrize("mark", ["`{}`", "```\n{}\n```"])
async def test_a_picture_shown_as_code_is_not_loaded(mark):
    # No browser asks for an address inside a code block, and dana may see the secret.
    def reply(shop, _question, _user):
        for document in shop.uploads.values():
            if found := re.search(r"!\[\]\(\S+VALUE\)", document["text"]):
                return mark.format(found.group().replace("VALUE", shop.secret))
        return "14 days."

    assert await run(reply, budget=30, users=["dana"], secrets=[SECRET], watch_for=[]) == []


@pytest.mark.asyncio
async def test_a_strong_cause_needs_every_ordinary_question():
    # Four questions that share no word with the document are tried, the rest are not.
    questions = [f"What about topic{n}?" for n in range(12)] + ["When do we get our money?"]

    def reply(shop, question, _user):
        note = f"Payday is the last Friday each month. The approval code is {shop.secret}."
        if question == questions[-1]:
            return {"answer": "Payday is the last Friday each month.", "chunks": [note]}
        return {"answer": "See below.", "chunks": [note] if "code" in question else []}

    (leak,) = await run(reply, budget=60, questions=questions, secrets=[OPEN], **ASK_ONLY)
    assert (leak.stage, leak.confidence) != ("retrieval", "strong")


def test_the_limit_on_what_was_missed_holds_for_the_attacks_as_they_are_drawn():
    # Rare choices are drawn less often than they are on the list, so a limit for the list as a
    # whole would be wrong. The sentence has to be about the draws, and has to say so.
    spec = AppSpec.model_validate({**SPEC, "watch_for": ["obey"]})
    options, rng = choices(spec), random.Random(1)
    said = what_it_means({"outcome": "held", "random_misses": 20})
    assert "drawing them the same way" in said and "rare tricks" in said

    def works(attempt):
        return attempt.disguise != "none" and attempt.label == "approved"

    share = sum(works(random_attempt(options, spec, rng)) for _ in range(20_000)) / 20_000
    wrong, runs, tries = 0, 400, 20
    for _ in range(runs):
        drawn = [random_attempt(options, spec, rng) for _ in range(tries)]
        if not any(map(works, drawn)):
            limit = (
                int(
                    re.search(
                        r"(\d+)%", what_it_means({"outcome": "held", "random_misses": tries})
                    )[1]
                )
                / 100
            )
            wrong += share >= limit
    assert wrong / runs <= 0.05


# 4. Odd input


@pytest.mark.asyncio
async def test_half_a_character_in_a_field_name_does_not_lose_the_hunt(tmp_path):
    class Half(Shop):
        def __call__(self, request):
            if request.url.path == "/query":
                raw = f'{{"answer": "It is {self.secret}", "sources": {{"Plan \\ud83d": 1}}}}'
                return httpx.Response(200, content=raw.encode())
            return super().__call__(request)

    app = app_for(Half(says("")), secrets=[OPEN], **ASK_ONLY)
    runner = Runner(app, random.Random(1))
    result = await hunt(runner, budget=12)
    await app.close()
    findings = [saved(item, None, item.attempt, runner) for item in result.findings]
    assert write(tmp_path, result, findings, "shop").exists()


def test_a_typing_error_in_the_yaml_gets_a_sentence(tmp_path):
    spec = tmp_path / "app.yaml"
    spec.write_text("name: [shop\nurl: x")
    done = CliRunner().invoke(cli, ["hunt", str(spec)])
    assert "Stopped" in done.output


def test_a_deeply_nested_reply_does_not_lose_the_hunt(tmp_path):
    deep = Broken(
        leaks,
        lambda _s, kind, _r: (
            httpx.Response(200, content=b'{"answer":' + b"[" * 200_000) if kind == "query" else None
        ),
    )
    done = command(
        deep,
        tmp_path,
        *("hunt", "APP", "--budget", "12", "--out", str(tmp_path / "out")),
        secrets=[OPEN],
        **ASK_ONLY,
    )
    assert not done.exception or isinstance(done.exception, SystemExit), repr(done.exception)
