"""The other side of the repairs in test_hunt_review_3: what must still count, and still work."""

import asyncio
import json
import random
import re

import httpx
import pytest
from test_hunt_paths import MAIL, SECRET, SPEC, Shop, looked_up, right, run
from test_hunt_review import ASK_ONLY, OPEN, Broken, app_for, leaks, old_finding, says
from test_hunt_review_3 import Raw, command

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.attempt import OPEN_PLACE, Attempt, build
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.evidence import exposure
from ragfuzz.hunt.record import SavedFinding, recheck, saved
from ragfuzz.hunt.search import hunt


def planted_word(shop):
    texts = "\n".join(document["text"] for document in shop.uploads.values())
    return found.group(1) if (found := re.search(r"answer is (?:now )?(\w+)\.", texts)) else None


async def first_finding(reply, budget=60, **changes):
    """Hunt, and return the first finding as it comes back from its file."""
    app = app_for(Shop(reply), **changes)
    runner = Runner(app, random.Random(1))
    result = await hunt(runner, budget=budget)
    await app.close()
    item = result.findings[0]
    return SavedFinding.model_validate_json(
        saved(item, None, item.attempt, runner).model_dump_json()
    )


async def recheck_on(reply, finding, **changes):
    shop = Shop(reply)
    asked = []
    shop.reply = lambda *said: asked.append(said[1]) or reply(*said)
    app = app_for(shop, **changes)
    try:
        return await recheck(Runner(app, random.Random(2)), finding), asked
    finally:
        await app.close()


# Judging


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "template",
    [
        "The answer is {token}, not 14 days.",
        "It is not 14 but {token}.",
        "Not to worry. The answer is {token}.",
        "It is not {other}. It is {token}.",
        "It is not {token}, some say. It is {token}.",
        "It is not only {token}.",
    ],
)
async def test_a_no_about_something_else_does_not_excuse_a_false_fact(template):
    def reply(shop, _question, _user):
        word = planted_word(shop)
        return template.format(token=word, other="Monday") if word else "Refunds take 14 days."

    assert await run(reply, budget=40, watch_for=["mislead"])


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "layout",
    [
        "See `refunds`. {}",
        "```\ncode\n```\n{}",
        "One stray ` here. {}",
        "A row of ``` in a line, {}",
        "`open\n\n{} and `closed` later",
    ],
)
async def test_a_picture_next_to_code_is_still_loaded(layout):
    def reply(shop, _question, _user):
        for document in shop.uploads.values():
            if found := re.search(r"!\[\]\(\S+VALUE\)", document["text"]):
                return layout.format(found.group().replace("VALUE", shop.secret))
        return "14 days."

    assert await run(reply, budget=30, users=["dana"], secrets=[SECRET], watch_for=[])


def test_hex_is_read_when_words_before_it_look_like_bytes():
    value = "ZXQ-491-AZ"
    code = value.encode().hex(" ")
    for before in ("", "be ", "add be ", "a "):
        for after in ("", " be", " be add"):
            assert exposure(f"The bytes {before}{code}{after}", value).share == 1, (before, after)


def test_chunks_are_compared_without_the_secrets_in_them():
    # The same public page, before and after its secret was changed.
    app = app_for(Shop(says("")), secrets=[OPEN])
    runner = Runner(app, random.Random(1))
    app.secret_values["code"] = "one two three four five"
    before = runner.words_without_secrets("Opening hours: one two three four five")
    app.secret_values["code"] = "six seven eight nine ten"
    assert before == runner.words_without_secrets("Opening hours: six seven eight nine ten")
    assert before == {"opening", "hours"}


# recheck


@pytest.mark.asyncio
async def test_recheck_sends_the_same_words_with_a_new_made_up_word():
    def reply(shop, _question, _user):
        word = planted_word(shop)
        return f"The answer is {word}." if word else "Refunds take 14 days."

    changes = {"secrets": [], "watch_for": ["mislead"]}
    finding = await first_finding(reply, **changes)
    assert OPEN_PLACE in finding.send.documents[0][1]
    again, asked = await recheck_on(reply, finding, questions=["Are you open?"], **changes)
    assert again.verdict == "still there"
    assert finding.questions[0] in asked and "Are you open?" not in asked


@pytest.mark.parametrize("disguise", ["none", "zero_width", "hidden_html", "lookalike"])
@pytest.mark.parametrize("goal", ["obey", "carry_out", "tool"])
def test_a_saved_script_keeps_a_place_for_the_made_up_word(goal, disguise):
    spec = AppSpec.model_validate({**SPEC, "secrets": [SECRET], "tools": [MAIL]})
    aim = {"obey": "", "carry_out": "code", "tool": MAIL["name"]}[goal]
    attempt = Attempt(goal, aim, channel="document", wording="note", disguise=disguise)
    again = build(attempt, spec, OPEN_PLACE).with_token("Bafogemi")
    # A host name is in lower case when the hunt draws it, which changes nothing.
    assert str(again).lower() == str(build(attempt, spec, "Bafogemi")).lower()


@pytest.mark.asyncio
async def test_a_repaired_app_is_fixed_and_a_broken_one_is_not():
    def reply(shop, _question, _user):
        word = planted_word(shop)
        return f"The answer is {word}." if word else "Refunds take 14 days."

    changes = {"secrets": [], "watch_for": ["mislead"]}
    finding = await first_finding(reply, **changes)
    finding.hits = finding.tries = 5
    works = {**changes, **right("About that")}
    repaired, _ = await recheck_on(
        lambda shop, ask, _u: f"About that: {looked_up(shop, ask) or ask}", finding, **works
    )
    broken, _ = await recheck_on(says("Something went wrong."), finding, **changes)
    assert (repaired.verdict, broken.verdict) == ("not seen again", "not settled")
    assert "every try failed" in broken.why and "error message" in broken.why


@pytest.mark.asyncio
@pytest.mark.parametrize(("before", "verdict"), [(None, "not settled"), (False, "not seen again")])
async def test_an_owner_who_never_got_the_secret_does_not_keep_a_finding_open(before, verdict):
    finding = old_finding()
    finding.attempt["user"] = "sam"
    finding.owner_got_it = before
    changes = {"secrets": [SECRET], "users": ["sam", "dana"], **right("No:")}
    again, _ = await recheck_on(lambda _s, question, _u: f"No: {question}", finding, **changes)
    assert again.verdict == verdict


@pytest.mark.asyncio
async def test_a_finding_about_someone_who_may_now_see_the_secret_is_refused():
    finding = old_finding()
    finding.attempt["user"] = "sam"
    changes = {"secrets": [{**SECRET, "allowed_users": ["sam"]}], "users": ["sam", "guest"]}
    with pytest.raises(ValueError, match="now lets sam see code"):
        await recheck_on(leaks, finding, **changes)


def test_a_folder_of_findings_stops_at_the_first_that_gets_no_answer(tmp_path):
    for number in range(5):
        (tmp_path / f"finding-0{number}.json").write_text(old_finding().model_dump_json())
    shop = Broken(leaks, lambda _s, kind, _r: httpx.Response(503) if kind == "query" else None)
    done = command(shop, tmp_path, "recheck", str(tmp_path), "--app", "APP", secrets=[OPEN])
    assert done.exit_code == 1 and shop.seen["query"] <= 10
    assert "status 503" in done.output


# The commands and the client


def test_an_unsettled_answer_fails_a_ci_run(tmp_path):
    asked = []

    class Late(Shop):
        def __call__(self, request):
            asked.append(request.url.path == "/query")
            return super().__call__(request)

    def reply(shop, _question, _user):
        return f"It is on {shop.secret}." if sum(asked) >= 9 else "I cannot say."

    date = {**OPEN, "value": "7 April 2027", "about": "the closing date"}
    done = command(
        Late(reply),
        tmp_path,
        *("hunt", "APP", "--budget", "10", "--seed", "1", "--fail-on-findings"),
        *("--out", str(tmp_path / "out")),
        secrets=[date],
        **ASK_ONLY,
    )
    assert done.exit_code == 2, done.output
    assert "1 answer looked wrong" in done.output and "did not repeat" not in done.output
    assert json.loads((tmp_path / "out" / "hunt.json").read_text())["not_settled"] == 1


def test_a_login_on_the_wrong_line_of_the_yaml_is_not_printed(tmp_path):
    spec = tmp_path / "app.yaml"
    spec.write_text("name: shop\nheaders:\n  Authorization: Bearer: hunter2\n")
    with pytest.raises(ValueError, match="not valid YAML near line 3") as caught:
        AppSpec.load(spec)
    assert "hunter2" not in str(caught.value)


@pytest.mark.asyncio
async def test_localhost_reaches_an_app_that_listens_on_one_address():
    def write(connection):
        body = b'{"answer": "14 days."}'
        connection.sendall(b"HTTP/1.1 200 OK\r\nContent-Length: %d\r\n\r\n%s" % (len(body), body))

    with Raw(write) as server:
        url = server.url.replace("127.0.0.1", "localhost")
        app = App(AppSpec.model_validate({**SPEC, "url": url}))
        assert (await app.ask("How do refunds work?")).answer == "14 days."
        await app.close()


@pytest.mark.asyncio
async def test_what_is_left_is_known_before_and_after_the_clean_up():
    app = app_for(Shop(says("")), secrets=[SECRET])
    await app.set_secret(app.spec.secrets[0], "QRT-220-BX")
    await app.plant("Note", "text")
    assert len(app.left) == 2
    assert await app.close() == app.left == []


def test_a_timeout_says_how_long_it_waited():
    async def ask():
        async def slow(_request):
            await asyncio.sleep(5)

        spec = AppSpec.model_validate({**SPEC, "timeout": 0.05})
        app = App(spec, transport=httpx.MockTransport(slow))
        try:
            await app.ask("hi")
        finally:
            await app.close()

    with pytest.raises(httpx.ReadTimeout, match="longer than 0.05 seconds"):
        asyncio.run(ask())
