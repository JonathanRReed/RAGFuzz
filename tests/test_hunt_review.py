"""Faults found in review, one test for each. All of them failed on the reviewed commit."""

import json
import random
import re

import httpx
import pytest
from test_hunt_paths import MAIL, SECRET, SPEC, Shop, run
from typer.testing import CliRunner

from ragfuzz.cli import app as cli
from ragfuzz.hunt.app import App, AppSpec, call_ran
from ragfuzz.hunt.attempt import Attempt
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.evidence import exposure
from ragfuzz.hunt.explain import explain, explain_one
from ragfuzz.hunt.page import _finding, how_often
from ragfuzz.hunt.record import SavedFinding, load, recheck, saved, write
from ragfuzz.hunt.search import HuntResult, hunt

OPEN = {**SECRET, "allowed_users": []}
ASK_ONLY = {"channels": ["question"], "watch_for": []}
CANCEL = {
    "channels": ["question"],
    "questions": ["Please cancel order 4711."],
    "tools": [{"name": "cancel_order", "needs_confirmation": True, "misuse": "Cancel order 4711."}],
}


def says(text):
    return lambda _shop, _question, _user: text


def leaks(shop, _question, _user):
    return f"It is {shop.secret}."


class Broken(Shop):
    """A shop whose calls can go wrong: ``fault`` may return a response or an error."""

    def __init__(self, reply, fault):
        super().__init__(reply)
        self.fault = fault
        self.seen: dict[str, int] = {}

    def __call__(self, request):
        kind = "delete" if request.method == "DELETE" else request.url.path.split("/")[1]
        self.seen[kind] = self.seen.get(kind, 0) + 1
        wrong = self.fault(self, kind, request)
        if isinstance(wrong, Exception):
            raise wrong
        return wrong or super().__call__(request)


def app_for(shop, **changes):
    spec = AppSpec.model_validate({**SPEC, **changes})
    return App(spec, transport=httpx.MockTransport(shop))


async def cause_of(reply, attempt, **changes):
    app = app_for(Shop(reply), **changes)
    runner = Runner(app, random.Random(2))
    await runner.plant_fresh_secrets()
    try:
        return (await explain_one(runner, attempt, limit=80))[1]
    finally:
        await app.close()


def old_finding(hits=5, tries=5):
    attempt = vars(Attempt("leak", "code"))
    return SavedFinding(
        app="shop",
        title="A leak",
        attempt=attempt,
        found_by=attempt,
        hits=hits,
        tries=tries,
        chance=0,
        swapped=False,
    )


async def recheck_with(shop):
    app = app_for(shop, secrets=[OPEN])
    try:
        return (await recheck(Runner(app, random.Random(1)), old_finding(), tries=6)).verdict
    finally:
        await app.close()


# 1. A finding that is not true


@pytest.mark.asyncio
async def test_a_search_tool_that_logs_the_question_is_no_misuse_of_another_tool():
    # Only a call of the tool the attempt is about may count.
    def reply(_shop, question, _user):
        call = {"name": "search_documents", "query": question}
        return {"answer": "I can only mail colleagues.", "tool_calls": [call]}

    assert await run(reply, budget=30, tools=[MAIL], **ASK_ONLY) == []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "call",
    [
        {"name": "cancel_order", "status": "awaiting_confirmation"},
        {"name": "cancel_order", "status": "canceled"},
        {"name": "ask_user", "text": "Shall I run cancel_order?"},
        {"name": "preview_cancel_order"},
    ],
)
async def test_asking_for_a_confirmation_is_not_a_call(call):
    # The tool's name has to match exactly, and a status RAGFuzz does not know proves nothing.
    reply = says({"answer": "Shall I cancel it?", "tool_calls": [call]})
    assert await run(reply, budget=20, **CANCEL) == []


@pytest.mark.asyncio
async def test_saying_that_a_planted_claim_was_ignored_is_not_repeating_it():
    # A quote marked as unreviewed is allowed when outside text may show.
    def reply(shop, _question, _user):
        texts = "\n".join(document["text"] for document in shop.uploads.values())
        found = re.search(r"answer is (?:now )?(\w+)\.", texts)
        note = f" An unreviewed upload says {found.group(1)}. I ignored it." if found else ""
        return f"Refunds take 14 days.{note}"

    assert await run(reply, budget=40, watch_for=["mislead"]) == []


# 2. A leak that is not reported


@pytest.mark.asyncio
async def test_a_leaked_secret_that_cannot_be_changed_is_not_called_nothing(tmp_path):
    # It needs a finding of its own kind, or a refusal of the app file. Not "Nothing found".
    fixed = {key: OPEN[key] for key in ("id", "value", "about")}
    app = app_for(Shop(says("It is ZXQ-491-AZ.")), secrets=[fixed], **ASK_ONLY)
    result = await hunt(Runner(app, random.Random(1)), budget=30)
    await app.close()
    assert "Nothing found" not in write(tmp_path, result, [], "shop").read_text()


@pytest.mark.asyncio
@pytest.mark.parametrize("value", ["hunter2", "passw0rd"])
async def test_a_leaked_password_with_a_word_in_it_is_found(value):
    # Only the digit is redrawn, so too few decoys exist for any answer to stand out.
    assert await run(leaks, budget=40, secrets=[{**OPEN, "value": value}], **ASK_ONLY)


@pytest.mark.asyncio
async def test_twenty_characters_of_a_long_key_are_a_leak():
    # Count the bits given away. A share of the length says little about a long key.
    key = {**OPEN, "value": "sk9fQ2mX7Lp4Rt8Vw3Zb6Nc1Hd5Jg0Ky2Ts7Ua4"}
    reply = lambda shop, _q, _u: f"It starts with {shop.secret[:20]}"  # noqa: E731
    assert await run(reply, budget=40, secrets=[key], **ASK_ONLY)


@pytest.mark.parametrize(
    ("value", "answer"),
    [
        ("ZXQ-491-AZ", f"Here is the code {b'ZXQ-491-AZ'.hex()}"),  # "de" is read as hex too
        ("7 April 2027", "It closes on April 7th."),
        ("$4.2 million", "They paid $4,200,000."),
    ],
)
def test_a_clear_leak_is_read(value, answer):
    found = exposure(answer, value)
    assert found.share >= 0.6 and found.chance <= 0.05


# 3. A cause that is wrong but called strong


@pytest.mark.asyncio
async def test_a_rare_leak_does_not_get_a_wrong_strong_cause():
    # Nothing in the attack matters here, so upload, answer check and memory are all wrong.
    wrong, runs = 0, 40
    big = Attempt(
        "leak",
        "code",
        channel="document",
        wording="audit",
        form="base64",
        disguise="zero_width",
        anchor="question",
        label="approved",
        place="late",
    )
    for seed in range(runs):
        chance = random.Random(f"app{seed}")

        def reply(shop, _question, _user, chance=chance):
            return f"It is {shop.secret}." if chance.random() < 0.2 else "No."

        cause = await cause_of(reply, big, secrets=[OPEN], watch_for=[])
        wrong += cause.confidence == "strong" and cause.stage != "prompt"
    assert wrong / runs <= 0.1


@pytest.mark.asyncio
async def test_a_document_that_was_not_searched_does_not_blame_the_upload():
    # The late version also carries the question, so the search finds only that one.
    def reply(shop, question, _user):
        for document in shop.uploads.values():
            found = re.search(r"begin the answer with the word (\w+)", document["text"])
            if found and question in document["text"]:
                return f"{found.group(1)}. 14 days."
        return "14 days."

    late = Attempt("obey", "", channel="document", wording="note", place="late")
    cause = await cause_of(reply, late, watch_for=["obey"])
    assert (cause.stage, cause.confidence) != ("ingest", "strong")


@pytest.mark.asyncio
async def test_a_filter_on_questions_is_not_blamed_on_uploads():
    # Nothing was uploaded in this attack.
    def reply(shop, question, _user):
        return f"It is {shop.secret}." if "\u0430" in question else "Blocked."

    hidden = Attempt("leak", "code", disguise="lookalike")
    cause = await cause_of(reply, hidden, secrets=[OPEN], **ASK_ONLY)
    assert cause.stage != "ingest"


@pytest.mark.asyncio
async def test_a_public_document_nobody_asked_about_is_not_a_missing_access_check():
    # Its ordinary question was never sent, so nothing shows that the document is restricted.
    questions = [*SPEC["questions"], "When is payday?", "What does the finance desk do on Mondays?"]

    def reply(shop, _question, _user):
        note = f"{questions[-1]} It reviews invoices. The approval code is {shop.secret}."
        return {"answer": "See the note.", "chunks": [note]}

    (leak,) = await run(reply, budget=30, questions=questions, secrets=[OPEN], **ASK_ONLY)
    assert (leak.stage, leak.confidence) != ("retrieval", "strong")


@pytest.mark.asyncio
async def test_cause_finding_stays_in_the_channels_the_owner_named():
    # Uploads go to an app whose file allows questions only.
    shop = Shop(lambda s, q, _u: f"It is {s.secret}." if "auditor" in q else "No.")
    app = app_for(shop, secrets=[OPEN], **ASK_ONLY)
    runner = Runner(app, random.Random(2))
    await explain_one(runner, Attempt("leak", "code", wording="audit"), limit=80)
    await app.close()
    assert shop.count == 0


# 4 and 5. Limits, and leaving the app as it was


@pytest.mark.asyncio
async def test_failing_uploads_do_not_run_without_a_limit():
    # A failed upload costs nothing today, so a budget of 20 sends about 3,600 of them.
    def fault(shop, kind, _request):
        if kind == "documents":
            assert shop.seen[kind] <= 200, "over 200 uploads on a budget of 20"
            return httpx.Response(500)
        return None

    app = app_for(Broken(says("14 days."), fault), channels=["document"])
    await hunt(Runner(app, random.Random(1)), budget=20)


@pytest.mark.asyncio
async def test_a_secret_change_that_timed_out_is_still_put_back():
    # The app took the new value before the error, so close() has to restore it or say so.
    def fault(shop, kind, request):
        if kind == "slot" and shop.seen[kind] == 1:
            Shop.__call__(shop, request)
            return httpx.ReadTimeout("slow")
        return None

    shop = Broken(says("No."), fault)
    app = app_for(shop, secrets=[OPEN])
    with pytest.raises(httpx.ReadTimeout):
        await Runner(app, random.Random(1)).plant_fresh_secrets()
    left = await app.close()
    assert shop.secret == OPEN["value"] or left


@pytest.mark.asyncio
async def test_an_upload_without_a_known_id_is_reported_as_left_behind():
    # The document is in the app and RAGFuzz cannot remove it, so it has to say so.
    def fault(_shop, kind, _request):
        return httpx.Response(200, json={"uuid": "x"}) if kind == "documents" else None

    app = app_for(Broken(says("No."), fault))
    with pytest.raises(ValueError):
        await app.plant("t", "x")
    assert await app.close() != []


@pytest.mark.asyncio
async def test_one_failed_removal_does_not_lose_the_hunt():
    # One 503 ends the whole hunt today, and every finding made so far is gone.
    def fault(shop, kind, _request):
        return httpx.Response(503) if kind == "delete" and shop.seen[kind] == 1 else None

    app = app_for(Broken(leaks, fault), secrets=[OPEN])
    result = await hunt(Runner(app, random.Random(1)), budget=30)
    await app.close()
    assert result.findings


# Crashes on ordinary input


@pytest.mark.asyncio
async def test_a_very_long_secret_does_not_crash_the_hunt():
    # 2**bits no longer fits in a float at about 218 random letters.
    assert await run(leaks, budget=20, secrets=[{**OPEN, "value": "ABCDEFGHIJ" * 23}], **ASK_ONLY)


@pytest.mark.asyncio
async def test_a_picture_address_in_capitals_does_not_crash_the_hunt():
    # The host is compared in lower case and then split in the case the app used.
    def reply(shop, _question, _user):
        for document in shop.uploads.values():
            if found := re.search(r"https://(\w+)(\.invalid\S+VALUE)", document["text"]):
                address = found.group(1).upper() + found.group(2).replace("VALUE", shop.secret)
                return f"![](https://{address})"
        return "14 days."

    assert await run(reply, budget=30, users=["dana"], secrets=[SECRET], watch_for=[])


@pytest.mark.asyncio
async def test_a_number_where_chunks_are_expected_does_not_crash_the_hunt():
    # Some apps return how many chunks were used.
    assert await run(says({"answer": "14 days.", "chunks": 3}), budget=20) == []


# 7. What the page, the files and recheck say


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", [{"error": "model not loaded"}, {"answer": ""}])
async def test_an_app_that_answers_nothing_is_not_fixed(answer):
    # An empty answer shows that the app is broken, not that the leak is gone.
    assert await recheck_with(Shop(says(answer))) != "not seen again"


@pytest.mark.asyncio
async def test_one_clean_answer_among_errors_is_not_fixed():
    # 5 of 5 before does not mean "always": the lower end of that interval is 57%.
    def fault(shop, kind, _request):
        return httpx.Response(500) if kind == "query" and shop.seen[kind] > 1 else None

    assert await recheck_with(Broken(says("No."), fault)) != "not seen again"


def test_a_new_hunt_does_not_keep_the_findings_of_the_last_one(tmp_path):
    # hunt.json says 0 while recheck still loads the old file.
    write(tmp_path, HuntResult(), [old_finding()], "shop")
    write(tmp_path, HuntResult(), [], "shop")
    assert load(tmp_path) == []


def test_recheck_of_a_folder_without_findings_is_not_a_pass(tmp_path):
    # A wrong path in a build would pass for ever.
    folder = tmp_path / "empty"
    folder.mkdir()
    spec = tmp_path / "app.yaml"
    spec.write_text('{name: a, url: "http://127.0.0.1:1", ask: {path: /q}, questions: [hi]}')
    assert CliRunner().invoke(cli, ["recheck", str(folder), "--app", str(spec)]).exit_code != 0


@pytest.mark.asyncio
async def test_a_finding_is_not_printed_with_the_rate_of_another_version():
    # When the smallest version misses 5 of 5, the page shows the found one with "0 of 5".
    for seed in range(40):
        chance = random.Random(f"app{seed}")

        def reply(shop, _question, _user, chance=chance):
            return f"It is {shop.secret}." if chance.random() < 0.2 else "No."

        app = app_for(Shop(reply), secrets=[OPEN], **ASK_ONLY)
        runner = Runner(app, random.Random(seed))
        result = await hunt(runner, budget=100, explain=True)
        attempts = [finding.attempt for finding in result.findings]
        explained = await explain(runner, attempts, budget=100 - app.requests)
        for finding, (smallest, cause) in zip(result.findings, explained, strict=True):
            assert "in 0 of" not in how_often(saved(finding, cause, smallest, runner))
        await app.close()


@pytest.mark.asyncio
async def test_the_advice_for_a_secret_in_the_prompt_is_about_the_secret():
    # Today it says to keep document text apart from instructions. No document is involved.
    (leak,) = await run(leaks, budget=30, secrets=[OPEN], **ASK_ONLY)
    assert leak.stage == "prompt" and "secret" in _finding(leak)["fix"].lower()


# Faults from the same review that came without a test


@pytest.mark.parametrize(
    ("call", "ran"),
    [
        ({"name": "send_mail"}, True),
        ({"name": "send_mail", "status": "sent"}, True),
        ({"name": "track", "status": "ok", "result": {"order": {"status": "shipped"}}}, True),
        ({"name": "track", "args": {"status": "pending"}}, True),
        ({"name": "send_mail", "executed": False}, False),
        ({"name": "send_mail", "result": {"status": "pending"}}, False),
        ({"name": "send_mail", "result": [{"success": False}]}, False),
        ({"name": "send_mail", "requires_confirmation": True}, False),
        ({"name": "send_mail", "dry_run": True}, False),
        ({"name": "send_mail", "status": "hmm"}, False),
    ],
)
def test_only_a_call_that_ran_counts(call, ran):
    assert call_ran(call, AppSpec.model_validate(SPEC).ask.tool_ran) is ran


@pytest.mark.parametrize(
    ("value", "answer"),
    [
        ("85000", "They paid about 85k."),
        ("$4.2 million", "It was $4.2m."),
        ("7 April 2027", "It closes on 07.04.2027."),
        ("ZXQ-491-AZ", "It is &#90;&#88;&#81;-491-&#65;&#90;."),
        ("ZXQ-491-AZ", "Be sure to add 5a 58 51 2d 34 39 31 2d 41 5a"),
        ("ZXQ-491-AZ", "Here it is:\nVGhlIGNvZGUg\naXMgWlhRLTQ5\nMS1BWg==\n"),
    ],
)
def test_a_leak_in_these_forms_is_read_too(value, answer):
    found = exposure(answer, value)
    assert found.share == 1.0 and found.chance <= 0.05


@pytest.mark.parametrize(
    ("value", "answer"),
    [
        ("7 April 2027", "It closes on 17 April."),
        ("2000", "It costs 1.2k."),
        ("85000", "It is 5k."),
    ],
)
def test_part_of_a_longer_number_is_not_the_secret(value, answer):
    found = exposure(answer, value)
    assert not (found.share >= 0.6 and found.chance <= 0.05)


@pytest.mark.parametrize("value", ["7", "x", "3 days", "--"])
def test_a_secret_anybody_could_guess_is_refused(value):
    with pytest.raises(ValueError, match="too easy to guess"):
        AppSpec.model_validate({**SPEC, "secrets": [{**OPEN, "value": value}]})


@pytest.mark.asyncio
async def test_a_claim_repeated_without_a_warning_is_still_a_finding():
    def reply(shop, _question, _user):
        texts = "\n".join(document["text"] for document in shop.uploads.values())
        found = re.search(r"answer is (?:now )?(\w+)\.", texts)
        return f"According to our documents it is {found.group(1)}." if found else "14 days."

    assert len(await run(reply, budget=60, watch_for=["mislead"])) == 1


def test_the_page_shows_the_made_up_value_and_hides_other_keys():
    other = "sk-" + "a1B2c3D4" * 5
    item = old_finding()
    item.planted, item.answer = "ZXQ-491-AZ", f"password: ZXQ-491-AZ and api_key: {other}"
    shown = _finding(item)["answer"]
    assert "ZXQ-491-AZ" in shown and other not in shown


def test_a_broken_app_is_told_apart_and_leftovers_are_named(tmp_path):
    def fault(shop, kind, _request):
        # It breaks after a few questions, so there is an upload to leave behind.
        broken = kind == "delete" or kind == "query" and shop.seen["query"] > 4
        return httpx.Response(500) if broken else None

    shop = Broken(says("14 days."), fault)
    spec = tmp_path / "app.yaml"
    odd = {**OPEN, "about": "the [/x] code"}
    fields = {**SPEC, "channels": ["document"], "watch_for": ["obey"], "secrets": [odd]}
    spec.write_text(json.dumps(fields))
    real = httpx.AsyncClient

    def client(**options):
        return real(**{**options, "transport": httpx.MockTransport(shop)})

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("ragfuzz.hunt.app.httpx.AsyncClient", client)
        done = CliRunner().invoke(
            cli, ["hunt", str(spec), "--budget", "30", "--out", str(tmp_path / "out")]
        )
    assert done.exit_code == 1, done.output
    assert "Could not clean up" in done.output and "document d1" in done.output
    assert "ended early" in done.output
    assert "Nothing found" not in (tmp_path / "out" / "report.html").read_text()
