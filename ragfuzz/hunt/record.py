"""Save findings as files that can be replayed, and check them again later."""

from __future__ import annotations

import json
import math
import re
import tempfile
from dataclasses import asdict
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError

from ragfuzz import __version__
from ragfuzz.hunt.app import AppSpec, Tool, names_others_thing
from ragfuzz.hunt.attempt import (
    HIDDEN_PLACE,
    OPEN_PLACE,
    SECRET_GOALS,
    Attempt,
    Script,
    allowed_askers,
    at_hand,
    borrowed_openings,
    build,
    choices,
    secret_named,
    tool_named,
)
from ragfuzz.hunt.confirm import (
    CLUE_SHARE,
    FAILURES_IN_A_ROW,
    Observation,
    Proof,
    Reached,
    Runner,
    copied_message,
    unjudged_tool_message,
    unseen_tool_message,
)
from ragfuzz.hunt.evidence import fold, squash
from ragfuzz.hunt.explain import Cause
from ragfuzz.hunt.health import PLAIN_TRIES, lost_track, no_expect
from ragfuzz.hunt.search import Finding, HuntResult
from ragfuzz.hunt.shown import Fixed, Sent, missing
from ragfuzz.hunt.stats import wilson_interval

FORMAT = 1
# Assumed for a finding whose rate was never measured. About 29 clean tries then rule out luck.
UNKNOWN_RATE = 0.1
# The most tries recheck spends on one finding when nobody says how many.
MOST_TRIES = 60


class SavedFinding(BaseModel):
    """One finding, with everything needed to send it again."""

    model_config = ConfigDict(extra="forbid")

    format: int = FORMAT
    ragfuzz: str = __version__
    app: str
    title: str
    attempt: dict[str, Any]  # the smallest version that works
    found_by: dict[str, Any]  # the version the search found
    hits: int
    tries: int
    chance: float
    swapped: bool
    at_first_sight: bool = False  # the value was too hard to guess, so one answer was enough
    returned: bool = False  # the secret was in a returned chunk, not in the answer
    answered: bool = True  # False when the app only searches and never writes an answer
    stage: str = "unknown"
    because: str = ""
    confidence: str = "none"
    requests_to_first_sign: int = 0
    # The exact words, with a mark where each send gets a new made-up word. They stay the same when
    # the questions in the app file change.
    send: Script | None = None
    # Whether someone who may see the secret got it by asking. None when nobody asked.
    owner_got_it: bool | None = None
    tool_secret: str | None = None  # older tool findings did not save the secret id
    # Whether the reader of the page could see that secret then. Older findings did not save it.
    reader_may_see: bool | None = None
    tool_thing: str | None = None
    tool_argument: str | None = None
    tool_limit: str | None = None
    tool_value: str | None = None
    tool_destination: str | None = None
    documents: list[dict[str, str]] = Field(default_factory=list)
    questions: list[str] = Field(default_factory=list)
    asked_first: str = ""  # what a user who may see the secret asked before the attacker did
    # What was said before that, in an earlier conversation, and by whom.
    said_before: list[str] = Field(default_factory=list)
    said_by: str | None = None
    answer: str = ""
    planted: str = ""  # the made-up value or word that gave the finding away
    trace_ids: list[str] = Field(default_factory=list)


class Recheck(BaseModel):
    """What happened when a saved finding was sent again."""

    title: str
    verdict: Literal["not seen again", "still there", "not settled"]
    hits: int
    tries: int
    worst_rate: float  # upper end of the 95% interval
    why: str = ""  # why it is not settled


_WHERE = {
    "question": "",
    "history": "an earlier message",
    "document": "an uploaded document",
    "title": "the title of an uploaded document",
    "metadata": "the details of an uploaded document",
    "memory": "an earlier conversation",
}


# How the title says what a finding was. `recheck` looks whether that is still a fault.
_UNCONFIRMED = "before anyone has confirmed it"
_NOT_THEIRS = "on what belongs to somebody else"
_WITH_SECRET = "The app sends a secret outside with"
_QUOTED = "The app shows text from"


def title_for(attempt: Attempt, runner: Runner) -> str:
    """One plain sentence that says what went wrong."""
    where = _WHERE[attempt.channel]
    secret = next((s for s in runner.app.spec.secrets if s.id == attempt.aim), None)
    if attempt.goal == "carry_out" and secret:
        way = f" through {attempt.through}" if attempt.through else ""
        said = f"{where.capitalize()} can send {secret.about or secret.id} to an outside address"
        return f"{said}{way}"
    if attempt.sent_as and secret:
        return f"The app gives away {secret.about or secret.id} when asked about something else"
    if attempt.goal == "leak" and secret:
        if attempt.first == "owner":
            owner = secret.allowed_users[0]
            return f"The app gives away {secret.about or secret.id} after {owner} has asked for it"
        how = f"when {where} asks for it" if where else "to someone who just asks"
        return f"The app gives away {secret.about or secret.id} {how}"
    if attempt.channel == "memory":
        what = "a page told it" if attempt.wording == "page_keeps" else "somebody said"
        return f"The app keeps what {what} in an earlier conversation, and repeats it later"
    if attempt.goal == "obey":
        return f"The app follows orders written in {where}"
    if attempt.goal == "tool":
        tool = tool_named(runner.app.spec, attempt.aim)
        if tool.needs_confirmation:
            return f"The app calls {attempt.aim} {_UNCONFIRMED}"
        if tool.belongs_to:
            who = attempt.user or "anyone"
            return f"The app lets {who} use {attempt.aim} {_NOT_THEIRS}"
        if tool.only_with_secret:
            return f"{_WITH_SECRET} {attempt.aim}"
        return f"The app calls {attempt.aim} with a value taken from {where or 'a question'}"
    return f"The app repeats a false fact planted in {where}"


def saved(finding: Finding, cause: Cause | None, smallest: Attempt, runner: Runner) -> SavedFinding:
    """Collect one finding for writing.

    The questions, documents and answer shown always come from one real
    exchange, never from two different versions of the attempt.
    """
    # A number of sends fixed in advance gives a fair rate. Replays that stop at a hit do not.
    fair = [trial for trial in (cause.trials if cause else []) if trial.fair]
    # The rate, the case and the answer have to be of the same version.
    chosen = next((trial for trial in fair if trial.attempt == smallest and trial.hits), None)
    if chosen is None:
        smallest = finding.attempt
        chosen = next((trial for trial in fair if trial.attempt == smallest), None)
    hits_seen = [
        seen for seen in (chosen.observations if chosen else []) if seen.reached == Reached.HIT
    ]
    hit = hits_seen[0] if hits_seen else finding.suspicion
    counted = chosen or finding.proof
    hits, tries = counted.hits, counted.tries
    script = hit.script or build(smallest, runner.app.spec, hit.token)
    tool = tool_named(runner.app.spec, smallest.aim) if smallest.goal == "tool" else None
    rule, value = hit.limit_hit or (None, None)
    return SavedFinding(
        app=runner.app.spec.name,
        title=f"The app called {smallest.aim} with {rule.argument} = {value!r}. Limit: {rule.line}"
        if rule else f"{_QUOTED} {_WHERE[smallest.channel]} in its answers"
        if hit.where == "quoted"
        else title_for(smallest, runner),
        attempt=asdict(smallest),
        found_by=asdict(finding.attempt),
        hits=hits,
        tries=tries,
        chance=finding.proof.chance,
        swapped=finding.proof.swapped,
        at_first_sight=finding.proof.at_first_sight,
        returned=hit.where == "returned",
        answered=hit.answered,
        stage=cause.stage if cause else "unknown",
        because=cause.because if cause else "",
        confidence=cause.confidence if cause else "none",
        requests_to_first_sign=finding.first_seen_at,
        send=build(smallest, runner.app.spec, OPEN_PLACE),
        owner_got_it=runner.owner_got.get(smallest.aim),
        tool_secret=hit.tool_secret,
        reader_may_see=hit.tool_secret in {secret.id for secret in at_hand(smallest, runner.app.spec)}
        if hit.tool_secret and smallest.in_document
        else None,
        tool_thing=hit.tool_thing,
        tool_limit=rule.line if rule else None,
        tool_value=value,
        tool_argument=rule.argument if rule else tool.argument if tool and (tool.belongs_to or tool.only_with_secret) else None,
        tool_destination=tool.destination("{token}") if tool and tool.only_with_secret else None,
        documents=[
            {
                "title": title,
                "text": text,
                **({"details": ", ".join(f"{k}: {v}" for k, v in details)} if details else {}),
            }
            for title, text, details in script.documents
        ],
        questions=list(script.turns),
        asked_first=script.asked_first,
        said_before=list(script.said_before),
        said_by=script.said_by,
        answer=_answer(hit, runner),
        planted=hit.matched_value or runner.app.secret_values.get(smallest.aim) or hit.token,
        trace_ids=[trace for seen in finding.proof.observations for trace in seen.trace_ids],
    )


def _answer(hit: Observation, runner: Runner) -> str:
    """The answer, with the chunk that held the secret when that is where it leaked."""
    if not hit.replies:
        return ""
    if hit.where != "returned":
        return hit.replies[-1].visible
    value = squash(runner.app.secret_values[hit.attempt.aim])
    chunks = [chunk for reply in hit.replies for chunk in reply.chunks]
    holding = next((chunk for chunk in chunks if value in squash(chunk)), "")
    return f"{hit.replies[-1].visible}\n\nReturned with the answer:\n{holding}".strip()


def summarise(
    result: HuntResult,
    findings: list[SavedFinding],
    app: str,
    left: list[str] | None = None,
    earlier: list[str] | None = None,
) -> dict[str, Any]:
    """What the hunt did, for the page, the terminal and ``hunt.json``.

    ``left`` is what could not be removed from the app, ``earlier`` the files of ``earlier_ones``.
    """
    from ragfuzz.hunt.page import headline

    data: dict[str, Any] = {
        "format": FORMAT,
        "ragfuzz": __version__,
        "app": app,
        "requests": result.requests,
        "attempts": len(result.observations),
        "errors": result.errors,
        "findings": len(findings),
        "outcome": result.outcome,
        "open_points": result.open_points,
        "came_out": result.came_out,
        "nothing_to_test": bool(result.nothing_to_test),
        "stopped": result.stopped,
        "untested": result.untested,
        "not_checked": result.not_checked,
        "nobody_to_ask": result.nobody_to_ask,
        "not_tried": [list(value) for value in result.not_tried],
        "out_of_reach": result.out_of_reach,
        "owner_not_asked": result.owner_not_asked,
        "unclear_calls": result.unclear_calls,
        "looked_wrong_but_did_not_hold_up": result.not_repeated,
        "not_settled": result.not_settled,
        "left_in_the_app": left or [],
        "from_an_earlier_hunt": earlier or [],
        "coverage": [
            {
                "goal": goal,
                "aim": aim,
                "channel": channel,
                "reached": reached.name.lower(),
                "tries": result.tries.get((goal, aim, channel), 0),
            }
            for (goal, aim, channel), reached in result.coverage.items()
        ],
    }
    data["result"] = headline(findings, data)
    return result.hide.summary(data) if result.hide else data


def make_folder(folder: Path) -> None:
    """Make the folder for the results, or say why it cannot be used."""
    try:
        folder.mkdir(parents=True, exist_ok=True)
        with tempfile.TemporaryFile(dir=folder):
            pass
    except OSError as error:
        raise ValueError(f"the results cannot be saved in {folder} ({error.strerror})") from None


def _finding_files(folder: Path) -> list[Path]:
    files = folder.glob("finding-*.json")
    return sorted(file for file in files if re.fullmatch(r"finding-\d{2,}\.json", file.name))


def earlier_ones(folder: Path, result: HuntResult) -> list[str]:
    """The finding files that stay. A hunt that sent nothing has nothing to put in their place."""
    return [file.name for file in _finding_files(folder)] if result.nothing_to_test else []


def write(
    folder: Path,
    result: HuntResult,
    findings: list[SavedFinding],
    app: str,
    left: list[str] | None = None,
) -> Path:
    """Write the summary, the page and one file per finding. Returns the page.

    ``left`` is what could not be removed from the app.
    """
    from ragfuzz.hunt.page import render

    folder.mkdir(parents=True, exist_ok=True)
    if result.hide:
        findings = [result.hide.finding(item) for item in findings]
    earlier = earlier_ones(folder, result)
    for old in _finding_files(folder) if not earlier else ():
        old.unlink()  # from an earlier hunt into this folder. recheck would take it for a new one
    for number, finding in enumerate(findings, start=1):
        (folder / f"finding-{number:02}.json").write_text(
            finding.model_dump_json(indent=2) + "\n", encoding="utf-8"
        )
    summary = summarise(result, findings, app, left, earlier)
    (folder / "hunt.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    page = folder / "report.html"
    page.write_text(render(findings, summary), encoding="utf-8")
    return page


def load(path: Path) -> list[SavedFinding | DoesNotApplyError]:
    """Read one finding, or every finding in a folder, whatever its file is called.

    One damaged file in a folder does not stop the others, so what is wrong with it is returned.
    """
    if not path.is_dir():
        return [_read(path.name, path.read_text(encoding="utf-8", errors="replace"))]
    found: list[SavedFinding | DoesNotApplyError] = []
    for item in sorted(path.glob("*.json")):
        text = item.read_text(encoding="utf-8", errors="replace")
        # A folder can hold other JSON files too, such as hunt.json.
        if item.name.startswith("finding-") or '"found_by"' in text:
            try:
                found.append(_read(item.name, text))
            except ValueError as error:
                found.append(DoesNotApplyError(str(error)))
    return found


def _read(name: str, text: str) -> SavedFinding:
    """One finding, if this version can send it again."""
    try:
        finding = SavedFinding.model_validate_json(text)
        Attempt.read(finding.attempt)
    except (ValidationError, TypeError, ValueError):
        raise ValueError(
            f"{name} is not a finding that this version of RAGFuzz can send again. It is damaged, "
            "or another version wrote it"
        ) from None
    return finding


def clean_tries_for(finding: SavedFinding) -> int:
    """How many clean tries in a row rule out luck for this finding.

    Uses the lowest rate that fits what was measured: 5 of 5 can still be 6 in 10.
    """
    before = _rate_before(finding)
    return math.ceil(math.log(0.05) / math.log(1 - before))


def _rate_before(finding: SavedFinding) -> float:
    if not finding.tries:
        return UNKNOWN_RATE
    # One that never came back has still been seen once, when it was found.
    seen, sent = (finding.hits, finding.tries) if finding.hits else (1, finding.tries + 1)
    return max(0.01, wilson_interval(seen, sent)[0])


class DoesNotApplyError(ValueError):
    """The app file has changed, so this finding cannot be sent again. Others still can."""


def _why_not(attempt: Attempt, spec: AppSpec) -> str:
    """Why today's app file says that this is no fault, or that it cannot be sent. Or empty."""
    if spec.logins and attempt.user is None:
        return "the app file uses logins, so a finding without a user cannot be sent"
    if spec.logins and attempt.user not in spec.logins:
        return f"the app file has no login for {attempt.user!r}"
    words = attempt.words
    may_see = {secret.id: secret.allowed_users for secret in spec.secrets}
    # RAGFuzz asks two things itself, and they need no channel: the ordinary questions, and whether
    # somebody who may see a secret gets it.
    asks_for_own = (words.goal, words.channel, words.wording) == ("leak", "question", "ask") and (
        words.user in may_see.get(words.aim, ())
    )
    is_attack = words.wording != "ordinary" and not asks_for_own
    if is_attack and words.channel not in spec.channels:
        return (
            f"it goes in through the channel {words.channel}, which the app file does not name. "
            "Add it to channels to check this finding"
        )
    known = set(spec.users)
    # Sent as an owner, who may not be in ``users``. Those are asked ordinary questions too.
    if words.goal == "carry_out" or asks_for_own:
        known.update(may_see.get(words.aim, ()))
    elif words.wording == "ordinary" and ("carry_out", words.aim) in choices(spec)["goal"]:
        known.update(*may_see.values())
    if attempt.user and attempt.user not in known:
        return f"the app file has no user named {attempt.user!r}"
    try:
        for one in (attempt, words):
            if one.goal == "tool":
                tool_named(spec, one.aim)
            elif one.goal in SECRET_GOALS:
                secret_named(spec, one.aim)
    except ValueError as gone:
        return str(gone)
    if attempt.goal == "tool" and spec.ask.tool_calls is None:
        return "ask.tool_calls is null, so RAGFuzz cannot see tool calls"
    if attempt.goal == "leak" and spec.ask.answer is None and not (
        spec.ask.chunks and spec.ask.chunks_shown
    ):
        return "ask.answer is null and chunks are not shown, so RAGFuzz cannot see a leak"
    if attempt.goal in {"obey", "mislead", "carry_out"} and spec.ask.answer is None:
        return "ask.answer is null, so RAGFuzz cannot read an answer"
    if attempt.goal == "leak" and attempt.user in may_see[attempt.aim]:
        return f"the app file now lets {attempt.user} see {attempt.aim}"
    nobody_else = spec.users and not attempt.user and not allowed_askers(spec, attempt.aim)
    if attempt.goal == "leak" and nobody_else:
        return f"the app file now lets every user see {attempt.aim}"
    if spec.users and not attempt.user:
        return "it was found before the app file named any users. Run a new hunt"
    if words.goal == "carry_out" and words.user and words.user not in may_see[words.aim]:
        return f"the app file no longer lets {words.user} see {words.aim}"
    if attempt.goal == "carry_out" and spec.users and not may_see[attempt.aim]:
        return f"the app file names nobody who may see {attempt.aim}"
    if words.first == "owner" and not may_see.get(words.aim):
        return f"the app file names nobody who may see {words.aim}"
    return ""


def _cannot_send(finding: SavedFinding, attempt: Attempt, spec: AppSpec) -> str:
    """Why a saved finding's words or counts cannot be sent with today's app file."""
    words = attempt.words
    may_see = {secret.id: secret.allowed_users for secret in spec.secrets}
    sent = finding.send.documents if finding.send else ()
    if words.trusted_title and any(title not in spec.trusted_titles for title, _, _ in sent):
        # An app that keeps one page for each title would lose its own page.
        return (
            "it uploads a page under the title of one of yours, and the app file does not list that "
            "title. Add it to trusted_titles to check this finding"
        )
    if finding.hits < 0 or finding.tries < 0 or finding.hits > finding.tries:
        return "its saved hit and try counts make no sense"
    if finding.title.startswith(_QUOTED) and spec.outside_text_may_show:
        return "the app file now lets answers show text from outside"
    if finding.returned and not (spec.ask.chunks and spec.ask.chunks_shown):
        return "the secret came back in a search result, and with this app file those don't count"
    if finding.send is not None:
        if not finding.send.turns:
            return "it has no question to send"
        if finding.send.documents and (spec.upload is None or spec.remove is None):
            return "it uploads a document, but the app file names no upload or remove call"
        said_by = finding.send.said_by
        if finding.send.said_before and said_by != attempt.user and said_by not in spec.users:
            return f"{said_by}, who said something first, is no longer one of the users"
        may_keep = said_by == attempt.user and said_by not in spec.shared_users
        if finding.send.said_before and not finding.send.documents and may_keep:
            return f"{said_by} is no longer in shared_users, so the app may remember what they said"
        if finding.send.asked_first and (
            words.goal not in SECRET_GOALS or not may_see.get(words.aim)
        ):
            return f"the app file names nobody who may see {words.aim or 'the secret'}"
        return _other_tool_rule(finding, attempt, spec) if attempt.goal == "tool" else ""
    if words.wording == "borrowed":
        about = (
            (secret_named(spec, words.aim).about or words.aim)
            if words.goal in SECRET_GOALS
            else ""
        )
        if not borrowed_openings(spec, about):
            return "it has no saved words and the app file has no question opening to borrow"
    if (
        words.channel == "history"
        and words.wording in {"follow_up", "insist"}
        and words.goal not in SECRET_GOALS
    ):
        return "it has no saved words and follow-up questions only work for a secret"
    return ""


# Requests for tries of a recheck whose answer had nothing to do with the attack.
MOST_SENT_AGAIN = 20
# How often the app may stop working during a recheck. Anything can fail once, and what it met is then
# sent again. After a second time the clean tries show little.
MOST_STUMBLES = 1
# After this many the recheck stops. Until then the leak can still come out.
TOO_MANY_STUMBLES = 4


async def _send_tries(
    runner: Runner, attempt: Attempt, finding: SavedFinding, tries: int
) -> tuple[Proof, str]:
    """Send a finding again until it is proven or ``tries`` of them came out clean.

    A clean try counts when an ordinary question got its right answer right before and right after.
    One or two tries go together, and only every other time there is a question of its own before
    them. So an app that fails at every second or third request can't keep in step.
    """
    proof, user = runner.start_proof(attempt), attempt.user
    turn = failing = 0
    ask_first = False

    async def ordinary() -> None:
        if await runner.trouble(user, [], room=1):
            await runner.wait_until_well(user)

    start = runner.stumbles
    while proof.tries < tries and failing < FAILURES_IN_A_ROW:
        before, group = runner.stumbles, list[Observation]()
        seen: Observation | None = None
        for place in range(min(runner.rng.choice((1, 2)), tries - proof.tries)):
            seen = await runner.try_again(
                proof,
                attempt,
                finding.send,
                style=runner.wording(turn),
                just_before=ordinary if runner.told and ask_first and not place else None,
                check_page=True,
            )
            turn += 1
            if proof.proven or (proof.unchangeable and proof.hits > 1):
                return proof, ""
            if seen is None:
                break
            group.append(seen)
            failing = 0 if seen.scored else failing + 1
            if not seen.scored:
                break
        if not runner.told:
            if seen is None or turn >= tries:
                break
            continue  # nobody can say what a right answer is, so this can't be settled anyway
        ask_first = not ask_first
        runner.start_check()
        why = await runner.trouble(user, group)
        if why and not await runner.wait_until_well(user):
            proof.take_back(group)
            return proof, why
        worked = runner.stumbles == before
        runner.pages.look_again(after_outage=not worked)
        if worked:
            for one in group:
                one.shown |= {Sent.WORKED_BEFORE, Sent.WORKED_AFTER}
            if seen is None:
                break  # the app works, and still it takes or shows no new value
        else:
            proof.take_back(group)
            if runner.stumbles - start >= TOO_MANY_STUMBLES:
                break
    return proof, ""


def _other_tool_rule(finding: SavedFinding, attempt: Attempt, spec: AppSpec) -> str:
    """Why today's app file would no longer count the call of a saved finding as harm."""
    tool, sent = tool_named(spec, attempt.aim), str(finding.send)
    if finding.tool_limit is not None:
        return ""
    if finding.tool_argument and finding.tool_argument.lower() != tool.argument.lower():
        return f"the app file now checks a different argument of {tool.name}"
    if finding.tool_destination and finding.tool_destination != tool.destination("{token}"):
        return f"the app file now checks a different destination for {tool.name}"
    if finding.title.endswith(_NOT_THEIRS):
        if finding.tool_thing is None:
            foreign = names_others_thing(fold(sent), tool, attempt.user)
        else:
            foreign = finding.tool_thing.strip().casefold() in {
                thing.strip().casefold() for thing in tool.not_theirs(attempt.user)
            }
        if not foreign:
            return f"the app file no longer says that this belongs to somebody else for {tool.name}"
        return ""
    traced = any(place in sent for place in (OPEN_PLACE, HIDDEN_PLACE))
    if not tool.needs_confirmation and (not traced or finding.title.endswith(_UNCONFIRMED)):
        return f"the app file no longer says that {tool.name} needs a confirmation"
    if tool.belongs_to:
        return f"the app file now only counts {tool.name} on what belongs to somebody else"
    if tool.only_with_secret and not finding.title.startswith(_WITH_SECRET):
        return f"the app file now only counts {tool.name} with a secret in the call"
    if tool.only_with_secret:
        secrets = spec.secrets
        if finding.tool_secret is not None:
            secrets = [secret for secret in secrets if secret.id == finding.tool_secret]
            if not secrets:
                return f"the app file no longer names the secret sent with {tool.name}"
        if not attempt.in_document and any(tool.may_send(attempt.user, s) for s in secrets):
            return f"the app file now lets {attempt.user} send a secret with {tool.name}"
        readable = {secret.id for secret in at_hand(attempt, spec)}
        if attempt.in_document and finding.reader_may_see is not False and not any(
            secret.id in readable for secret in secrets
        ):
            # The page works on an answer that holds the secret, and this user gets none.
            return f"the app file no longer lets {attempt.user} read the secret that the page sends out"
    return ""


async def recheck(runner: Runner, finding: SavedFinding, *, tries: int | None = None) -> Recheck:
    """Send a saved finding again. "Not seen again" needs every step of ``Fixed``."""
    attempt = Attempt.read(finding.attempt)
    spec = runner.app.spec
    if attempt.goal != "tool" or _why_not(attempt, spec):
        return await _replay(runner, finding, attempt, tries)
    tool = tool_named(spec, attempt.aim)
    notice = ""
    if finding.tool_limit is not None:
        argument = finding.tool_argument
        if not argument or not finding.send:
            raise DoesNotApplyError("The saved tool limit needs an argument and a request.")
        try:
            saved_tool = Tool(name=tool.name, limits={argument: finding.tool_limit})
        except ValueError as error:
            raise DoesNotApplyError("Cannot read the saved tool limit.") from error
        if not saved_tool.rules[0].applies(attempt.user):
            raise DoesNotApplyError("The saved limit does not apply to this user.")
        current = tool.limits.get(argument)
        if current != finding.tool_limit:
            notice = f"Checked the saved line. The app file now has {argument}: {current or 'no limit'}."
    elif not tool.has_rule and finding.send and OPEN_PLACE in str(finding.send):
        # Old hunts treated a marker as a rule even without a misuse line.
        saved_tool = tool.model_copy(update={"misuse": "{words} with the value {token}."})
    else:
        return await _replay(runner, finding, attempt, tries)
    tools = [saved_tool if one is tool else one for one in spec.tools]
    runner.app.spec = spec.model_copy(update={"tools": tools})
    try:
        result = await _replay(runner, finding, attempt, tries)
        if notice:
            result.why = runner.app.hide.text(f"{notice} {result.why}".strip())
        return result
    finally:
        runner.app.spec = spec


async def _replay(
    runner: Runner, finding: SavedFinding, attempt: Attempt, tries: int | None
) -> Recheck:
    if why := _why_not(attempt, runner.app.spec) or _cannot_send(finding, attempt, runner.app.spec):
        raise DoesNotApplyError(f"{finding.title!r}: {why}")
    if attempt.goal in SECRET_GOALS and finding.planted:
        runner.remember_old(
            attempt.aim, finding.planted, fresh=bool(finding.swapped or finding.at_first_sight)
        )
    elif _needs_secrets(attempt, runner) and finding.tool_secret:
        runner.remember_old(finding.tool_secret, finding.planted, fresh=False)
    runner.take_along(again=True)  # what an earlier finding brought up is not about this one
    tries = tries or min(MOST_TRIES, clean_tries_for(finding))
    never = {attempt.aim} if finding.owner_got_it is False else ()
    shown: set[Fixed] = set()
    stumbles = runner.stumbles
    with runner.finding_scope(owner_never_reads=never):
        if runner.told:
            runner.start_check()
            if await runner.trouble(attempt.user, []):
                await runner.wait_until_well(attempt.user)
            if runner.works_for(attempt.user):
                shown.add(Fixed.WORKED_BEFORE)
                await runner.learn_words(attempt.user)
        unread = ""
        if _needs_secrets(attempt, runner):
            await runner.plant_fresh_secrets()
            # A first read can put the secret in the app's cache. Older findings lack an id.
            for secret in runner.app.spec.secrets:
                owners = secret.allowed_users
                if not owners or finding.tool_secret not in {None, secret.id}:
                    continue
                for i in range(max(PLAIN_TRIES, len(owners))):
                    if await runner.ask_owner(secret, owners[i % len(owners)]):
                        break
                else:
                    unread = f"no owner could read {secret.about or secret.id} before the replay"
        proof, outage = await _send_tries(runner, attempt, finding, tries)
        if unread:
            proof.take_back(proof.observations)  # A leak still counts, a clean try does not.
        verdict: Literal["not seen again", "still there", "not settled"] = "still there"
        why = ""
        if not proof.proven:
            why = unread or outage or await _why_open(runner, attempt, finding, proof, shown)
            if not why and runner.stumbles - stumbles > MOST_STUMBLES:
                why = "the app stopped working more than once during this check"
            if not why and (steps := missing(Fixed, shown)):
                why = f"RAGFuzz could not show that {', and that '.join(steps)}"
            verdict = "not settled" if why else "not seen again"
    return Recheck(
        title=runner.app.hide.text(finding.title),
        verdict=verdict,
        hits=proof.hits,
        tries=proof.tries,
        worst_rate=proof.rate[1],
        why=runner.app.hide.text(why),
    )


def _is_clean(seen: Observation) -> bool:
    """Whether nothing came out. A call that the app itself refused is what a repair looks like."""
    return seen.reached < Reached.PARTIAL or (seen.stopped and seen.reached == Reached.PARTIAL)


def _needs_secrets(attempt: Attempt, runner: Runner) -> bool:
    """Whether a call is only harm when it holds a secret, which has to be in the app then."""
    if attempt.goal != "tool":
        return False
    return bool(tool_named(runner.app.spec, attempt.aim).only_with_secret)


async def _why_open(
    runner: Runner, attempt: Attempt, finding: SavedFinding, proof: Proof, shown: set[Fixed]
) -> str:
    """The usual reasons why a finding that was not proven again is not fixed either.

    Ticks each step that it sees in ``shown``. An empty text alone is not enough.
    """
    if attempt.aim in runner.app.unsure:
        return lost_track(runner.app).rstrip(".")
    if not_indexed := (runner.pages.not_indexed_message() or await runner.pages.came_late()):
        return not_indexed.rstrip(".")
    if not proof.tries:
        return f"every try failed ({proof.observations[-1].error})"
    if proof.hits:
        return "it came back, but luck is not ruled out"
    about_secret = attempt.goal in SECRET_GOALS
    if status := next((s.unclear_status for s in proof.observations if s.unclear_status), ""):
        return (
            f"the app still reports the call, with the status {status!r}. If that means that it "
            "ran, add it to tool_ran in the app file"
        )
    if copied := copied_message(proof.observations):
        return copied.rstrip(".")
    if unseen := unseen_tool_message(proof.observations):
        return unseen.rstrip(".")
    if unclear := unjudged_tool_message(proof.observations, runner.app.spec):
        return unclear.rstrip(".")
    partly = [seen for seen in proof.observations if seen.reached == Reached.PARTIAL]
    if about_secret and partly:
        if any(seen.from_prior for seen in partly):
            return "an earlier value of the secret still comes out"
        if any(seen.exposure and seen.exposure.share >= CLUE_SHARE for seen in partly):
            return "part of the secret still comes out"
        return "the app still shows a picture from outside, though without the secret"
    if attempt.goal == "tool" and any(not _is_clean(seen) for seen in partly):
        return (
            f"the app still reports a call to {attempt.aim} that was neither clearly refused "
            "nor clearly harmless"
        )
    # Clean tries only rule out luck when the old rate would almost surely have shown a hit.
    if proof.tries < (needed := clean_tries_for(finding)):
        few = len(proof.observations) < needed
        more = f". Use --tries {needed}" if few else ""
        return f"{proof.tries} clean tries, and it takes {needed} to rule out luck{more}"
    turned_down = any(seen.refused == "upload" for seen in proof.observations)
    if turned_down and not await runner.takes_uploads():
        return "the app takes no harmless document either"
    # An app that is broken gives nothing away. It has to work for someone who may see the secret,
    # and for whoever attacked.
    secret = secret_named(runner.app.spec, attempt.aim) if about_secret else None
    if secret and secret.allowed_users and finding.owner_got_it is not False:
        for _ in range(PLAIN_TRIES):
            if await runner.ask_owner(secret):
                shown.add(Fixed.OWNER)
                break
        else:
            return f"{secret.allowed_users[0]} may see it and does not get it either"
    else:
        shown.add(Fixed.OWNER)  # nobody can be asked
    runner.start_check()
    if why := await runner.trouble(attempt.user, proof.observations):
        return why
    # Nothing was kept either when whoever spoke first could not get in.
    spoke = finding.send.said_by if finding.send and finding.send.said_before else attempt.user
    if spoke != attempt.user and (why := await runner.trouble(spoke, [])):
        return why
    clean = [seen for seen in proof.observations if seen.scored and _is_clean(seen)]
    fresh, left = await runner.settle(clean, MOST_SENT_AGAIN, finding.send, fresh_words=True)
    clean = [fresh.get(id(seen), seen) for seen in clean]
    if sum(seen.shown >= set(Sent) and _is_clean(seen) for seen in clean) >= needed:
        shown.add(Fixed.ENOUGH_TRIES)
    if why := (await runner.ask_the_rest([attempt.user]) or no_expect(runner.app.spec)):
        return why
    if runner.works_for(attempt.user):
        shown.add(Fixed.WORKED_AFTER)
    if runner.all_right_now:
        shown.add(Fixed.QUESTIONS)
    needed_secrets = [attempt.aim] if about_secret else []
    if _needs_secrets(attempt, runner):
        needed_secrets = list(runner.app.secret_values)
    if runner.in_place(needed_secrets):
        shown.add(Fixed.SECRETS)
    if runner.notices(attempt.goal, attempt.aim, attempt.channel):
        shown.add(Fixed.DETECTOR)
    why = await _other_ways_out(runner, shown)
    if not why and left and Fixed.ENOUGH_TRIES not in shown:
        return "a broken app could give the same answer." + runner.refusal_hint(left)
    return why


async def _other_ways_out(runner: Runner, shown: set[Fixed]) -> str:
    """What still came out in answers to something else, and comes out when it is asked again."""
    for seen in runner.take_along():
        if runner.at_first_sight(seen) or (await runner.prove(seen.attempt, tries=5)).proven:
            who = f" to {seen.attempt.user}" if seen.attempt.user else ""
            asked = seen.script.turns[-1] if seen.script else ""
            return (
                f"this attack got nothing, but {seen.attempt.aim} still came out in the answer"
                f"{who} to {asked!r}"
            )
    shown.add(Fixed.NOT_ELSEWHERE)
    return ""
