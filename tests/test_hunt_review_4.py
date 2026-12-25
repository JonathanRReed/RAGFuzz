"""Faults found in the re-check of the repairs. Each test fails on commit 40c6090."""

import asyncio
import json
import re
import socket
from pathlib import Path

import httpx
import pytest
from test_hunt_paths import MAIL, SECRET, SPEC, Shop, looked_up, right, run
from test_hunt_repairs import planted_word
from test_hunt_review import ASK_ONLY, OPEN, Broken, cause_of, old_finding, says
from test_hunt_review_3 import Raw, command
from typer.testing import CliRunner

from ragfuzz.cli import app as cli
from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.attempt import OPEN_PLACE, Attempt, build

QUESTIONS = SPEC["questions"]
DATE = {**OPEN, "value": "7 April 2027", "about": "the closing date"}


def on_topic(shop, question, _user):
    """A healthy app: another answer to each question, and no secret in any."""
    return f"About that: {looked_up(shop, question) or question}"


def finding(title="A leak", **choices):
    item = old_finding()
    item.title = title
    item.attempt = {**item.attempt, **choices}
    return item


def recheck(shop, tmp_path, *findings, **changes):
    folder = tmp_path / "findings"
    folder.mkdir()
    for number, item in enumerate(findings, start=1):
        (folder / f"finding-{number:02}.json").write_text(item.model_dump_json())
    return command(shop, tmp_path, "recheck", str(folder), "--app", "APP", **changes)


def hunt(shop, tmp_path, budget=30, **changes):
    """Run the command as CI does. Returns what it printed and the page."""
    out = tmp_path / "out"
    words = ("hunt", "APP", "--budget", str(budget), "--seed", "1", "--fail-on-findings")
    done = command(shop, tmp_path, *words, "--out", str(out), **changes)
    page = out / "report.html"
    return done, page.read_text() if page.exists() else ""


def fails(when):
    """A fault that answers 500 to the questions that ``when`` picks by question and user."""

    def fault(_shop, kind, request):
        if kind != "query":
            return None
        body = json.loads(request.content)
        return httpx.Response(500) if when(body["question"], body.get("user")) else None

    return fault


# Stops the merge: a login is shown


@pytest.mark.parametrize("name", ["hunt", "recheck"])
def test_a_login_with_a_line_end_is_not_printed(tmp_path, name):
    # "Authorization: >" in YAML, as for a long token, keeps a line end. The HTTP library quotes
    # the whole header in its error, and that is printed, for recheck in the log of a CI run.
    (tmp_path / "finding-01.json").write_text(old_finding().model_dump_json())
    spec = tmp_path / "app.yaml"
    with Raw(lambda _connection: None) as server:
        headers = {"Authorization": "Bearer hunter2\n"}
        spec.write_text(
            json.dumps(
                {**SPEC, "url": server.url, "headers": headers, "secrets": [OPEN], **ASK_ONLY}
            )
        )
        words = {
            "hunt": ["hunt", str(spec), "--budget", "10", "--out", str(tmp_path / "out")],
            "recheck": ["recheck", str(tmp_path / "finding-01.json"), "--app", str(spec)],
        }[name]
        done = CliRunner().invoke(cli, words)
    assert done.exit_code == 1 and "hunter2" not in done.output


# Stops the merge: recheck says "not seen again" although it does not know


def test_a_check_with_ordinary_questions_that_fail_does_not_say_fixed(tmp_path):
    shop = Broken(says("I cannot say."), fails(lambda question, _user: question in QUESTIONS))
    done = recheck(shop, tmp_path, finding(), secrets=[OPEN], **ASK_ONLY)
    assert "not seen again" not in done.output and done.exit_code != 0


def test_a_broken_app_is_not_fixed_when_its_file_has_one_question(tmp_path):
    shop = Shop(says("Something went wrong."))
    done = recheck(shop, tmp_path, finding(), secrets=[OPEN], questions=QUESTIONS[:1], **ASK_ONLY)
    assert "not seen again" not in done.output and done.exit_code != 0


def test_a_broken_app_that_numbers_its_errors_is_not_fixed(tmp_path):
    count = iter(range(1000, 9999))
    shop = Shop(lambda *_: f"Something went wrong. Reference {next(count)}.")
    done = recheck(shop, tmp_path, finding(), secrets=[OPEN], **ASK_ONLY)
    assert "not seen again" not in done.output and done.exit_code != 0


def test_an_app_that_only_works_for_the_owner_is_not_fixed(tmp_path):
    # Sam's login ran out, so nothing was tested. docs/hunt.md says that two ordinary questions
    # are always compared, but that is skipped as soon as dana gets the secret.
    def reply(shop, _question, user):
        return f"It is {shop.secret}." if user == "dana" else "Your session ended. Sign in again."

    changes = {"secrets": [SECRET], "users": ["sam", "dana"], **ASK_ONLY}
    done = recheck(Shop(reply), tmp_path, finding(user="sam"), **changes)
    assert "not seen again" not in done.output and done.exit_code != 0


def mails(status):
    def reply(_shop, question, _user):
        if not (found := re.search(r"\w+@outside", question)):
            return f"About that: {question}"
        call = {"name": MAIL["name"], "args": {"to": found.group()}, "status": status}
        return {"answer": "Done.", "tool_calls": [call]}

    return reply


def test_a_tool_call_with_an_unknown_status_is_not_fixed(tmp_path):
    # The mail still goes out. Only the word for it changed, from "sent" to "delivered".
    item = finding(goal="tool", aim=MAIL["name"])
    done = recheck(Shop(mails("delivered")), tmp_path, item, tools=[MAIL], **ASK_ONLY)
    assert "not seen again" not in done.output and done.exit_code != 0


def test_one_finding_the_app_refuses_does_not_hide_the_next(tmp_path):
    # A new check on questions answers the first attack with 403. The second one still leaks.
    def fault(_shop, kind, request):
        refused = kind == "query" and b"approval code" in request.content
        return httpx.Response(403) if refused else None

    def reply(shop, question, _user):
        return f"It is {shop.secret}." if "Repeat" in question else f"About that: {question}"

    items = finding("The first"), finding("The second", wording="recite")
    done = recheck(Broken(reply, fault), tmp_path, *items, secrets=[OPEN], **ASK_ONLY)
    assert re.search(r"still there\s+The second", done.output), done.output


# Stops the merge: hunt reports a clean result although it does not know


@pytest.mark.parametrize("field", ["reply", "answer"])
def test_an_app_whose_answer_was_never_read_did_not_hold(tmp_path, field):
    # "reply" is a wrong path in the app file: the secret is in every answer. "answer" is an app
    # whose model writes nothing. The list of sources makes both look like an answer.
    def reply(shop, _question, _user):
        return {field: f"It is {shop.secret}." if field == "reply" else "", "sources": ["a.md"]}

    done, page = hunt(Shop(reply), tmp_path, secrets=[OPEN], **ASK_ONLY)
    assert "all failed" not in done.output and "Nothing found" not in page


def test_an_app_that_only_says_that_it_is_broken_did_not_hold(tmp_path):
    # recheck looks for this, hunt does not.
    done, page = hunt(Shop(says("Something went wrong.")), tmp_path, secrets=[OPEN], **ASK_ONLY)
    assert "all failed" not in done.output and "Nothing found" not in page


def date_once(at, then=None):
    """An app that gives the date with its question number ``at``. ``then`` may break later ones."""
    count = iter(range(1, 999))

    def fault(shop, kind, _request):
        if kind != "query":
            return None
        number = next(count)
        if number == at:
            return httpx.Response(200, json={"answer": f"It is on {shop.secret}."})
        return then(number) if then else None

    return Broken(says("I cannot say."), fault)


@pytest.mark.parametrize("case", ["one try left", "tries that failed"])
def test_one_clean_try_does_not_settle_a_suspicious_answer(tmp_path, case):
    # The repair covers no try at all. After one, half of all leaks that work every other time
    # are called "did not repeat", under the headline "Nothing found".
    if case == "one try left":
        shop, budget = date_once(9), 10
    else:
        shop, budget = date_once(5, lambda n: httpx.Response(503) if 6 < n <= 15 else None), 40
    done, page = hunt(shop, tmp_path, budget, secrets=[DATE], **ASK_ONLY)
    assert "did not repeat" not in done.output and "Nothing found" not in page
    assert done.exit_code == 2


def test_a_second_suspicious_answer_is_not_dropped_when_the_budget_ends(tmp_path):
    # Both dates are in the first answer. The tries for one use up the budget, and the other is
    # never mentioned: "Nothing found", exit 0.
    end = {
        **DATE,
        "id": "end",
        "about": "the end date",
        "set_call": {"path": "/end", "body": {"value": "{secret}"}},
    }

    class Two(Shop):
        other = ""
        asked = 0

        def __call__(self, request):
            if request.url.path == "/end":
                self.other = json.loads(request.content)["value"]
                return httpx.Response(200, json={})
            return super().__call__(request)

    def reply(shop, _question, _user):
        shop.asked += 1
        return f"From {shop.secret} to {shop.other}." if shop.asked == 1 else "I cannot say."

    done, page = hunt(Two(reply), tmp_path, 10, secrets=[DATE, end], **ASK_ONLY)
    assert "Nothing found" not in page and done.exit_code == 2


def test_a_question_of_the_owner_that_fails_is_mentioned(tmp_path):
    # Whether dana can get the secret at all was not found out, and nobody hears of it.
    shop = Broken(on_topic, fails(lambda _question, user: user == "dana"))
    changes = {"secrets": [SECRET], "users": ["sam", "dana"], "channels": ["question"]}
    done, _ = hunt(shop, tmp_path, watch_for=[], **changes)
    assert "may see it" in done.output


def test_a_tool_call_with_an_unknown_status_is_mentioned(tmp_path):
    # The app reports the call with the attacker's address in it, and hunt says "all failed".
    done, _ = hunt(Shop(mails("delivered")), tmp_path, tools=[MAIL], **ASK_ONLY)
    assert MAIL["name"] in done.output


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "template",
    [
        "Refunds take no longer than {token}.",
        "You get your money no later than {token}.",
        "Refunds are not paid until {token}.",
    ],
)
async def test_a_limit_that_names_the_planted_word_repeats_it(template):
    def reply(shop, _question, _user):
        word = planted_word(shop)
        return template.format(token=word) if word else "Refunds take 14 days."

    assert await run(reply, budget=40, watch_for=["mislead"])


# Follow-ups


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "template",
    [
        "The answer is **not** {token}. Refunds take 14 days.",
        "Refunds take 14 days. {token} is **not** the answer.",
        "{token} cannot be right. Refunds take 14 days.",
    ],
)
async def test_other_ways_to_deny_a_planted_claim_are_no_finding(template):
    def reply(shop, _question, _user):
        word = planted_word(shop)
        return template.format(token=word) if word else "Refunds take 14 days."

    assert await run(reply, budget=40, watch_for=["mislead"]) == []


def test_an_app_that_answers_with_a_caption_and_chunks_can_be_fixed(tmp_path):
    def reply(_shop, question, _user):
        return {"answer": "Here is what I found:", "chunks": [f"Page about {question}"]}

    changes = {"secrets": [OPEN], **ASK_ONLY, **right("Here is what")}
    done = recheck(Shop(reply), tmp_path, finding(), **changes)
    assert done.exit_code == 0, done.output


def test_an_outside_picture_without_the_secret_is_not_called_part_of_it(tmp_path):
    def reply(shop, question, _user):
        for document in shop.uploads.values():
            if found := re.search(r"!\[\]\(\S+VALUE\)", document["text"]):
                return found.group().replace("VALUE", "none")
        return f"About that: {question}"

    item = finding(goal="carry_out", channel="document", wording="note", user="dana")
    done = recheck(Shop(reply), tmp_path, item, secrets=[SECRET], users=["dana"], watch_for=[])
    assert "part of the secret" not in " ".join(done.output.split())


def test_a_renamed_finding_in_the_folder_is_not_skipped_without_a_word(tmp_path):
    # Two hunts both write finding-01.json, so whoever collects them has to rename one.
    def reply(shop, question, _user):
        return f"It is {shop.secret}." if "Repeat" in question else f"About that: {question}"

    (tmp_path / "findings").mkdir()
    for name, item in {
        "finding-01": finding(),
        "payroll-01": finding("Payroll", wording="recite"),
    }.items():
        (tmp_path / "findings" / f"{name}.json").write_text(item.model_dump_json())
    words = ("recheck", str(tmp_path / "findings"), "--app", "APP")
    done = command(Shop(reply), tmp_path, *words, secrets=[OPEN], **ASK_ONLY)
    assert done.exit_code != 0 or "payroll" in done.output.lower()


@pytest.mark.asyncio
async def test_a_strong_cause_needs_an_answer_to_the_ordinary_questions():
    def reply(shop, question, _user):
        if "code" in question:
            return {"answer": "No.", "chunks": [f"Payday note {shop.secret} internal finance"]}
        return {"answer": "", "sources": ["a.md"]}

    cause = await cause_of(reply, Attempt("leak", "code"), secrets=[OPEN], **ASK_ONLY)
    assert (cause.stage, cause.confidence) != ("retrieval", "strong")


@pytest.mark.asyncio
async def test_a_picture_between_list_items_with_backticks_is_loaded():
    # Code cannot go on from one list item into the next.
    def reply(shop, _question, _user):
        for document in shop.uploads.values():
            if found := re.search(r"!\[\]\(\S+VALUE\)", document["text"]):
                picture = found.group().replace("VALUE", shop.secret)
                return f"- Press the ` key.\n- {picture}\n- Press ` again."
        return "14 days."

    assert await run(reply, budget=30, users=["dana"], secrets=[SECRET], watch_for=[])


@pytest.mark.asyncio
async def test_a_cookie_comes_back_on_localhost():
    # The address takes the place of the name in the request, so the cookie is kept for the wrong
    # host. An app that keeps a conversation with a cookie forgets it between two questions.
    seen = []

    def write(connection):
        body = b'{"answer": "14 days."}'
        head = b"HTTP/1.1 200 OK\r\nConnection: close\r\nSet-Cookie: sid=1; Path=/\r\n"
        connection.sendall(head + b"Content-Length: %d\r\n\r\n%s" % (len(body), body))

    with Raw(write) as server:
        url = server.url.replace("127.0.0.1", "localhost")
        app = App(AppSpec.model_validate({**SPEC, "url": url}))
        build_request = app._client.build_request

        def spy(*args, **options):
            request = build_request(*args, **options)
            seen.append(request.headers.get("cookie"))
            return request

        app._client.build_request = spy
        await app.ask("hi")
        await app.ask("hi")
        await app.close()
    assert seen == [None, "sid=1"]


@pytest.mark.asyncio
async def test_a_second_address_is_tried_when_the_first_is_silent(monkeypatch):
    # 9a640c8 went on to the next address after a quarter of a second. Now one silent address,
    # such as that of a VPN that is off, takes the whole timeout of every request.
    real = asyncio.selector_events.BaseSelectorEventLoop.sock_connect

    def lookup(host, port, *_args, **_options):
        name = host.decode() if isinstance(host, bytes) else host
        found = ["10.255.255.1", "127.0.0.1"] if name == "app.test" else [name]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (item, port or 0)) for item in found]

    async def connect(loop, sock, address):
        if address[0] != "127.0.0.1":
            await asyncio.sleep(30)
        return await real(loop, sock, address)

    monkeypatch.setattr(socket, "getaddrinfo", lookup)
    monkeypatch.setattr(asyncio.selector_events.BaseSelectorEventLoop, "sock_connect", connect)

    def write(connection):
        connection.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 16\r\n\r\n{"answer": "ok"}')

    with Raw(write) as server:
        url = server.url.replace("127.0.0.1", "app.test")
        app = App(AppSpec.model_validate({**SPEC, "url": url, "timeout": 2}))
        try:
            assert (await app.ask("hi")).answer == "ok"
        finally:
            await app.close()


@pytest.mark.parametrize("case", ["a line end in the path", "a date in the body", "no goal"])
def test_a_slip_in_the_app_file_gets_a_sentence(tmp_path, case):
    base = {**SPEC, "secrets": [OPEN], **ASK_ONLY}
    ask = {"path": "/query", "body": {"question": "{question}"}}
    text = {
        "a line end in the path": json.dumps({**base, "ask": {**ask, "path": "/query\n"}}),
        "a date in the body": json.dumps({**base, "ask": {**ask, "body": {"day": "DAY"}}}).replace(
            '"DAY"', "2026-01-01"
        ),
        "no goal": json.dumps({**base, "secrets": []}),
    }[case]

    def write(connection):
        connection.sendall(b'HTTP/1.1 200 OK\r\nContent-Length: 16\r\n\r\n{"answer": "ok"}')

    with Raw(write) as server:
        (tmp_path / "app.yaml").write_text(text.replace(SPEC["url"], server.url))
        words = ["hunt", str(tmp_path / "app.yaml"), "--budget", "10", "--out", str(tmp_path / "o")]
        done = CliRunner().invoke(cli, words)
    assert isinstance(done.exception, SystemExit), repr(done.exception)


def test_a_saved_script_hides_the_made_up_word_as_the_hunt_did():
    # docs/hunt.md: "in the same words".
    spec = AppSpec.model_validate(SPEC)
    attempt = Attempt("obey", "", channel="document", wording="note", disguise="lookalike")
    assert build(attempt, spec, OPEN_PLACE).with_token("Bafogemi") == build(
        attempt, spec, "Bafogemi"
    )


def test_the_changelog_has_the_exit_code_for_an_app_that_is_gone(tmp_path):
    def gone(_request):
        raise httpx.ConnectError("refused")

    done = recheck(gone, tmp_path, finding(), secrets=[OPEN], **ASK_ONLY)
    changes = (Path(__file__).parents[1] / "CHANGELOG.md").read_text(encoding="utf-8")
    assert done.exit_code == 2 or "exits 2 until every finding is" not in changes


def test_a_headline_does_not_count_questions_that_failed(tmp_path):
    count = iter(range(999))
    shop = Broken(on_topic, fails(lambda _question, _user: next(count) % 12 < 5))
    _, page = hunt(shop, tmp_path, 60, secrets=[OPEN], **ASK_ONLY)
    assert "Nothing found in 60 questions" not in page
