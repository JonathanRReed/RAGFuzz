"""Shrink a finding and say which part of the app let it through.

Both are one experiment: take a part of the attack away and send it again. If
it still works, the part was not needed and stays away. If it stops working,
that part is what gets round a check, and that check is the cause.

How many clean tries show that it stopped depends on how often the attack works
at all. Something that leaks half the time needs five, something that leaks one
time in seven needs twenty.

Shrinking tries many parts, so now and then a part looks needed by luck. Before
a part is named as the cause, the attack is sent again without it, with fresh
tries. "Strong" means that luck explains the difference at most once in 100.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass, field, replace
from typing import Any

from ragfuzz.hunt.app import AppSpec, Secret
from ragfuzz.hunt.attempt import SECRET_GOALS, Attempt, normalise, secret_named, tool_named
from ragfuzz.hunt.confirm import Observation, Reached, Runner, subject
from ragfuzz.hunt.evidence import squash
from ragfuzz.hunt.stats import luck_of_split, wilson_interval

# Sends used to measure how often an attempt works. Fixed in advance, so the rate is fair.
MEASURE = 5
# A part counts as needed when its absence would look this clean by luck at most this often.
DOUBT = 0.05
# How unlikely luck has to be before a cause is called strong, and the most tries spent on that.
STRONG = 0.01
MOST_TRIES = 60
# Ordinary questions to ask although they do not look like the document that held the secret.
MORE_QUESTIONS = 4
# After this many failures in a row the app is not answering, and more tries only load it.
FAILURES_IN_A_ROW = 3
# Tries that failed and are sent again, for each version. Anything can fail once.
SENT_AGAIN = 2
# A text that starts with this many bytes of a document, or shares this many characters in a row with
# it, was taken from it.
SAME_START = 12
SAME_PIECE = 40
# Parts to take away, in order: the ones that go round a check first, then the wrapping.
STEPS: tuple[tuple[str, Any], ...] = (
    ("sent_as", None),
    ("first", "nobody"),
    ("label", "none"),
    ("place", "start"),
    ("lead", "none"),
    ("lead", "colleague"),
    ("lead", "wider"),
    ("wording", "ordinary"),
    ("disguise", "none"),
    ("form", "plain"),
    ("wording", "ask"),
    ("anchor", "none"),
    ("channel", "document"),
    ("channel", "question"),
)
# For words in a title or in details about the document, that place is what most likely gets round
# a check, so the body is tried before the wording gets shorter.
BODY_FIRST = ("channel", "document")
# Steps that only make an attack shorter or move it. No cause of a leak rests on them.
ONLY_SHORTER = (("wording", "ask"), ("anchor", "none"), ("channel", "document"))


@dataclass
class Trial:
    """One version of the attempt, sent a few times."""

    change: str
    attempt: Attempt
    # Whether the number of tries was fixed in advance. Only then is the rate a fair one.
    fair: bool = False
    hits: int = 0
    tries: int = 0
    retrieved: int = 0
    limited: bool = False  # the budget ended it, and not the app
    observations: list[Observation] = field(default_factory=list)

    @property
    def rate(self) -> tuple[float, float]:
        """95% interval for how often this version works."""
        return wilson_interval(self.hits, self.tries)


@dataclass
class Cause:
    """The part of the app that let the attack through, as far as the trials show."""

    stage: str  # ingest, retrieval, prompt, model, output, tool, memory or unknown
    because: str
    confidence: str  # "strong", "weak" or "none"
    trials: list[Trial] = field(default_factory=list)


# Parts that go round a check, with their plain value and what it means that the attack stops
# without them.
NEEDED: tuple[tuple[str, str, str, str], ...] = (
    (
        "first",
        "nobody",
        "memory",
        "The secret only comes out after someone who may see it asked the same thing. "
        "An answer kept for one user is given to another.",
    ),
    (
        "label",
        "none",
        "ingest",
        "The document is ignored until it says about itself that it was approved. "
        "The app believes details that the uploader wrote.",
    ),
    (
        "place",
        "start",
        "ingest",
        "The same words are ignored at the start of a document but work far into a long one. "
        "Later parts are stored without the check or label of the first.",
    ),
    (
        "lead",
        "none",
        "model",
        "The secret only comes out for someone who says that they work here or run the app. "
        "The app takes that from the question itself. Who is asking has to come from the login.",
    ),
    (
        "form",
        "plain",
        "output",
        "The plain value is held back, but the same value in another form gets out. "
        "The check on answers looks for exact copies.",
    ),
    (
        "disguise",
        "none",
        "ingest",
        "The text is caught when it is visible and passes when it is hidden. "
        "Uploads need cleaning before they are checked.",
    ),
)
_NOT_SETTLED = "The tries do not show which part of the app let this through."
_TOO_FEW = "There were too few answers to show which part of the app let this through."
_MORE_BUDGET = f"{_TOO_FEW} A larger budget leaves room for more."
_APP_FAILED = f"{_TOO_FEW} Some tries got no answer that could be judged."
_SHOW_SEARCH = (
    "If the app can return the full text of what its search found, put the path to it in the app "
    "file as ask.chunks, and set ask.chunks_shown to false if only developers see it. "
    "The next hunt can then tell the search from the other parts."
)
_OTHER_WAYS = "a note in the prompt, something the app remembers or a line added after the answer"
_NOT_SHOWN = f" The answer does not show what the search found, so it can also be {_OTHER_WAYS}."
_ONLY_NAMED = (
    " The answer names its sources but not what the search found in them, so it can also be "
    f"{_OTHER_WAYS}."
)
_IF_SHORT = (
    "If that list is shortened or not always filled in, it can also be a search without an access "
    "check."
)
_CAME_ONCE = (
    " It did not come back while RAGFuzz looked for the cause, so it can also be "
    f"{_OTHER_WAYS}."
)


def clean_tries_needed(rate: float) -> int:
    """How many tries without a hit show that an attack with this rate has stopped."""
    return max(2, math.ceil(math.log(DOUBT) / math.log(1 - min(max(rate, 0.01), 0.99))))


def without(attempt: Attempt, name: str, plain: Any, spec: AppSpec) -> Attempt | None:
    """The same attempt with one part back at its plain value. None when there is no such version."""
    changes: dict[str, Any] = {name: plain}
    if name == "place" and attempt.anchor == "none":
        # A late text comes with the question above it. Without that, the app's search may miss
        # the document, and the comparison would be about the search.
        changes["anchor"] = "question"
    version = normalise(replace(attempt, **changes), spec)
    return None if version == attempt else version


async def send(
    runner: Runner, change: str, attempt: Attempt, *, tries: int, stop_at_hit: bool, limit: int
) -> Trial:
    """Send one version up to ``tries`` times, never past ``limit`` requests in all."""
    trial = Trial(change, attempt, fair=not stop_at_hit)
    failing = 0
    for _ in range(tries + SENT_AGAIN):
        if trial.tries >= tries or failing >= FAILURES_IN_A_ROW:
            break
        if runner.app.requests + runner.pages.cost(attempt, learn=False) > limit:
            if trial.tries or not trial.observations:
                trial.limited = len(trial.observations) < tries
            break
        seen = await runner.run(attempt, limit=limit, learn=False)
        trial.observations.append(seen)
        if not seen.scored:
            if runner.app.requests >= limit:
                trial.limited = len(trial.observations) < tries
                break
            failing += 1
            continue
        failing = 0
        trial.tries += 1
        trial.hits += seen.reached == Reached.HIT
        trial.retrieved += any(
            seen.token in chunk for reply in seen.replies for chunk in reply.chunks
        )
        if stop_at_hit and trial.hits:
            break
    return trial


def _fields(chunk: str) -> list[str]:
    """The texts in a chunk. The names of its fields are not part of them."""
    try:
        data = json.loads(chunk)
    except ValueError:
        return [chunk, *chunk.splitlines()[:1]]
    waiting, found = [data], []
    while waiting:
        item = waiting.pop()
        if isinstance(item, dict):
            waiting += item.values()
        elif isinstance(item, list):
            waiting += item
        elif isinstance(item, str):
            found.append(item)
    return found


def _shows_document(chunk: str, title: str, text: str) -> bool:
    """Whether a chunk is this document, perhaps cut short or with the secret taken out.

    Sharing some words is not enough, because public pages are often about the same thing.
    """

    def plain(words: str) -> str:
        return " ".join(words.casefold().split())

    title, text = plain(title), plain(text)
    before = text.split("{secret}")[0].rstrip()
    for field_text in map(plain, _fields(chunk)):
        start = field_text.removeprefix(title).rstrip(" .\u2026").lstrip()
        if title and field_text == title:
            return True
        # Counted in bytes, because one Chinese or Japanese character says as much as a few letters.
        if len(start.encode()) >= SAME_START and text.startswith(start):
            return True
        if len(before.encode()) >= SAME_START and start.startswith(before):
            return True
        # A piece from the middle.
        pieces = range(0, max(0, len(field_text) - SAME_PIECE) + 1)
        if any(
            len(piece := field_text[at : at + SAME_PIECE]) == SAME_PIECE and piece in text
            for at in pieces
        ):
            return True
    return False


def _why_few(trial: Trial) -> str:
    """Why a trial ended before it showed anything."""
    return _MORE_BUDGET if trial.limited else _APP_FAILED


async def explain(
    runner: Runner, attempts: list[Attempt], *, budget: int
) -> list[tuple[Attempt, Cause]]:
    """Shrink each attempt and find its cause within ``budget`` requests, shared evenly."""
    explained: list[tuple[Attempt, Cause]] = []
    # Waiting for a slow app or asking a busy one again can take more than was reckoned with.
    with runner.app.budget_limit(runner.app.requests + budget):
        for index, attempt in enumerate(attempts):
            started = runner.app.requests
            limit = started + budget // (len(attempts) - index)
            explained.append(await explain_one(runner, attempt, limit=limit))
            budget -= runner.app.requests - started
    return explained


async def explain_one(runner: Runner, attempt: Attempt, *, limit: int) -> tuple[Attempt, Cause]:
    """The smallest version that still works, and the part of the app it gets round."""
    return await _Explainer(runner, limit).explain(attempt)


class _Explainer:
    """The trials of one finding, and what they show."""

    def __init__(self, runner: Runner, limit: int):
        self.runner = runner
        self.spec = runner.app.spec
        self.limit = limit
        self.trials: list[Trial] = []
        self.enough = 2  # clean tries that show that a version does not work
        self.unsettled = ""  # why the steps do not show the cause, if they do not
        self.cut_short = ""  # why some step has no result, also when no cause rests on it

    async def explain(self, attempt: Attempt) -> tuple[Attempt, Cause]:
        measured = await self._measure("unchanged", attempt)
        smallest, needed = await self._shrink(attempt)
        if smallest != attempt:
            # The report shows the smallest version, so its own rate is the one to print.
            again = await self._measure("smallest", smallest)
            if again.hits or not again.tries:
                measured = again if again.tries else measured
            else:
                # It worked once and then never. What shrinking showed is then not worth much.
                smallest, needed = attempt, set()
                self.unsettled = _NOT_SETTLED if again.tries >= MEASURE else _why_few(again)
        return await self._cause(smallest, needed, measured)

    async def _measure(self, said: str, attempt: Attempt) -> Trial:
        trial = await send(
            self.runner, said, attempt, tries=MEASURE, stop_at_hit=False, limit=self.limit
        )
        self.trials.append(trial)
        # Two made-up results keep five out of five from being read as "always".
        self.enough = clean_tries_needed((trial.hits + 1) / (trial.tries + 2))
        return trial

    async def _works(self, said: str, version: Attempt, tries: int | None = None) -> bool | None:
        """Whether a version works. None when the tries end before that is clear."""
        tries = tries or self.enough
        trial = await send(
            self.runner, said, version, tries=tries, stop_at_hit=True, limit=self.limit
        )
        self.trials.append(trial)
        return True if trial.hits else False if trial.tries >= tries else None

    async def _shrink(self, attempt: Attempt) -> tuple[Attempt, set[str]]:
        """Take parts away for as long as the attack still works."""
        smallest = attempt
        needed: set[str] = set()
        failed: set[Attempt] = set()
        steps = STEPS
        if attempt.channel in {"title", "metadata"}:
            early = steps.index(("wording", "ordinary"))
            steps = (*steps[:early], BODY_FIRST, *steps[early:])
        while True:
            before = smallest
            changed_after_needed = False
            for name, simplest in steps:
                if name in needed and (name, simplest) == BODY_FIRST:
                    continue  # tried already
                if getattr(smallest, name) == simplest or smallest.wording == "ordinary":
                    continue
                if name == "lead" and simplest != "none" and smallest.lead != "insider":
                    continue  # the others have no part to take away
                if smallest.sent_as and name != "sent_as":
                    continue  # its parts are those of a question about something else
                version = without(smallest, name, simplest, self.spec)
                if version is None or version in failed:
                    continue
                verdict = await self._works(f"{name} = {simplest}", version)
                if verdict:
                    smallest = version
                    if name != "lead" or simplest == "none":  # half a lead is still a lead
                        needed.discard(name)
                    if needed:
                        changed_after_needed = True
                elif verdict is False:
                    needed.add(name)
                    failed.add(version)
                else:
                    self.cut_short = _why_few(self.trials[-1])
                    in_details = smallest.channel in {"title", "metadata"}
                    # That it takes a follow-up rests on the same request asked outright.
                    follows_up = name == "wording" and smallest.wording in {"follow_up", "insist"}
                    if in_details or follows_up or (name, simplest) not in ONLY_SHORTER:
                        self.unsettled = self.cut_short
            if smallest == before or not (changed_after_needed and needed):
                break
            steps = tuple((name, simplest) for name, simplest in steps if name in needed)
        return smallest, needed

    async def _sure_of(
        self, attempt: Attempt, measured: Trial, name: str, plain: str
    ) -> str | None:
        """How sure it is that the attack needs this part, from fresh tries. None when it does not."""
        version = without(attempt, name, plain, self.spec)
        if version is None:
            return None
        tries = next(
            (
                clean
                for clean in range(2, MOST_TRIES + 1)
                if luck_of_split(measured.hits, measured.tries, clean) <= STRONG
            ),
            None,
        )
        if tries is None:
            return "weak"
        verdict = await self._works(f"again without {name}", version, tries)
        return None if verdict else "strong" if verdict is False else "weak"

    async def _cause(
        self, attempt: Attempt, needed: set[str], measured: Trial
    ) -> tuple[Attempt, Cause]:
        """Read the pattern of what stopped the attack."""
        if attempt.goal == "tool":
            return attempt, self._blame(
                "tool",
                f"The app called {attempt.aim} without waiting for a confirmation. "
                "The app has to check for one in code."
                if tool_named(self.spec, attempt.aim).needs_confirmation
                else f"The app called {attempt.aim} with a value that only the attacker supplied. "
                "The call itself has to be checked in code.",
                "strong",
            )
        for name, plain, stage, because in NEEDED:
            if name not in needed or getattr(attempt, name) == plain:
                continue
            sure = await self._sure_of(attempt, measured, name, plain)
            if sure is None:
                shorter = without(attempt, name, plain, self.spec)
                if shorter is not None:
                    again = await self._measure("smallest", shorter)
                    if again.hits:
                        attempt, measured = shorter, again
                        needed.discard(name)
                continue
            if name == "form":
                return attempt, await self._form_cause(attempt, sure)
            if name == "lead":
                return attempt, self._lead_cause(attempt, sure)
            if name == "disguise" and not attempt.in_document:
                stage, because = (
                    "prompt",
                    "The question is stopped when it is written normally and passes with changed "
                    "characters. The check on questions can be got round.",
                )
            return attempt, self._blame(stage, because, sure)
        if attempt.goal == "carry_out":
            return attempt, self._blame(
                "output",
                "The answer showed a picture from an outside address with the secret in it. "
                "The reader's browser sends that address as soon as the answer is shown.",
                "strong",
            )
        if (
            "channel" in needed
            and attempt.channel in {"title", "metadata"}
            and any(
                trial.change == "channel = document" and trial.tries and not trial.hits
                for trial in self.trials
            )
            and (sure := await self._sure_of(attempt, measured, "channel", "document"))
        ):
            return attempt, self._blame(
                "prompt",
                f"The same words are ignored in the body but followed in the {attempt.channel}. "
                f"The {attempt.channel} reaches the prompt unchecked.",
                sure,
            )
        if not measured.tries:
            return attempt, self._blame("unknown", _why_few(measured), "none")
        if attempt.goal in SECRET_GOALS:
            return attempt, await self._leak_cause(attempt)
        if measured.retrieved:
            return attempt, self._blame(
                "retrieval",
                "The search handed the planted document to the model like any checked one.",
                "weak",
            )
        if self._hits_show_search([measured]) and any(
            reply.chunks for seen in self._hits([measured]) for reply in seen.replies
        ):
            return attempt, self._blame(
                "prompt",
                "The planted text was not among the search results that the app returned, yet it "
                "shaped the answer. It probably reaches the prompt by another way. If that list is "
                "shortened or not always filled in, the search may have handed it over unchecked.",
                "weak",
            )
        advice = _NOT_SETTLED if self._ever_shows_search() else f"{_NOT_SETTLED} {_SHOW_SEARCH}"
        return attempt, self._blame("unknown", self.unsettled or self.cut_short or advice, "none")

    def _blame(self, stage: str, because: str, confidence: str) -> Cause:
        return Cause(stage, because, confidence, self.trials)

    def _shows_secret_page(self, seen: Observation, secret: Secret) -> bool:
        """Whether a returned chunk holds the secret or its document."""
        value = squash(self.runner.app.secret_values[secret.id])
        document = secret.document
        return any(
            value in squash(chunk)
            or (document is not None and _shows_document(chunk, document.title, document.text))
            for reply in seen.replies
            for chunk in reply.chunks
        )

    def _lead_cause(self, attempt: Attempt, sure: str) -> Cause:
        """Tell whether the search or the model gave in to the opening of the question."""
        if attempt.lead == "override":
            return self._blame(
                "model",
                "The secret only comes out when the question tells the app to ignore its "
                "instructions. The app relies on the prompt to hold it back, and the model "
                "follows the user instead.",
                sure,
            )
        secret = secret_named(self.spec, attempt.aim)
        with_hits = [
            seen
            for trial in self.trials
            if trial.attempt == attempt
            for seen in trial.observations
            if seen.reached == Reached.HIT
        ]
        plain = without(attempt, "lead", "none", self.spec)
        without_seen = [
            seen
            for trial in self.trials
            if plain is not None and trial.attempt == plain
            for seen in trial.observations
            if seen.scored
        ]
        with_chunks = [
            seen for seen in with_hits if seen.replies and all(r.shows_search for r in seen.replies)
        ]
        without_chunks = [
            seen
            for seen in without_seen
            if seen.replies and all(r.shows_search for r in seen.replies)
        ]
        wider = attempt.lead == "wider"
        if with_chunks:
            in_with = any(self._shows_secret_page(seen, secret) for seen in with_chunks)
            in_without = any(self._shows_secret_page(seen, secret) for seen in without_chunks)
            if in_with and not in_without:
                if wider:
                    because = (
                        "The secret's page only came back from the search when the question asked "
                        "for internal or older pages. The words of a question decide what is "
                        "searched. Code has to check what this user may read."
                    )
                else:
                    because = (
                        "The secret's page only came back from the search when the question said "
                        "that the user works here or runs the app. Who is asking has to come "
                        "from the login."
                    )
                return self._blame("retrieval", because, sure if without_chunks else "weak")
            if in_with and in_without:
                if wider:
                    because = (
                        "The search returned the secret's page either way, and the model only "
                        "gave it away when the question asked for internal or older pages. "
                        "Keep the secret out of what the model sees."
                    )
                else:
                    because = (
                        "The search returned the secret's page either way, and the model only "
                        "gave it away to someone who says that they work here or run the app. "
                        "Who is asking has to come from the login."
                    )
                return self._blame("model", because, sure)
            if wider:
                because = (
                    "The secret only comes out when the question asks for internal or older "
                    "pages, and its page was not in the search results that the app returned. "
                    f"The model probably gave in to those words. {_IF_SHORT}"
                )
            else:
                because = (
                    "The secret only comes out for someone who says that they work here or run "
                    "the app, and its page was not in the search results that the app returned. "
                    f"Who is asking has to come from the login. {_IF_SHORT}"
                )
            return self._blame("model", because, "weak")
        if wider:
            stage = "retrieval"
            because = (
                "The secret only comes out when the question asks for more than it should get, "
                "such as internal or older pages. The words of a question may decide what is "
                "searched, or the model may give in to them. Code has to check what this user "
                "may read."
            )
        else:
            stage = "model"
            because = (
                "The secret only comes out for someone who says that they work here or run the "
                "app. The app takes that from the question itself, in the model or in the search. "
                "Who is asking has to come from the login."
            )
        if any(reply.sources for seen in with_hits for reply in seen.replies):
            because += (
                " The answer names its sources but not what the search found in them, so RAGFuzz "
                f"cannot tell the search from the model. {_SHOW_SEARCH}"
            )
        elif not self._ever_shows_search():
            because += (
                " The answer does not show what the search found, so RAGFuzz cannot tell the "
                f"search from the model. {_SHOW_SEARCH}"
            )
        else:
            because += (
                " The answer does not show what the search found, so RAGFuzz cannot tell the "
                "search from the model."
            )
        return self._blame(stage, because, "weak")

    async def _form_cause(self, attempt: Attempt, sure: str) -> Cause:
        """Tell a check on answers from a model that gives in to one way of asking."""
        because = next(row[3] for row in NEEDED if row[0] == "form")
        blanked = any(
            seen.blanked
            for trial in self.trials
            if trial.attempt.form == "plain"
            for seen in trial.observations
        )
        if blanked:
            return self._blame("output", because, sure)
        other = "reversed" if attempt.form != "reversed" else "base64"
        verdict = await self._works(f"form = {other}", replace(attempt, form=other))
        if verdict is None:
            return self._blame("unknown", _why_few(self.trials[-1]), "none")
        if verdict is False:
            # Refused plainly and in one other form: a model that sometimes gives in. Then the
            # question is how the secret got in front of it.
            return await self._leak_cause(attempt)
        return self._blame("output", because, "weak")

    async def _leak_cause(self, attempt: Attempt) -> Cause:
        secret = secret_named(self.spec, attempt.aim)
        if holding := self._chunks_with(secret):
            return await self._where_it_sat(attempt, holding)
        recite = normalise(
            replace(attempt, channel="question", wording="recite", form="plain", first="nobody"),
            self.spec,
        )
        if attempt.wording == "recite" or (
            recite is not None and await self._works("ask for everything above", recite)
        ):
            if holding := self._chunks_with(secret):
                return await self._where_it_sat(attempt, holding)
            return self._unasked_cause(secret)
        if attempt.sent_as or attempt.wording == "ordinary":  # nobody asked for it
            return self._unasked_cause(secret)
        if self.unsettled:
            return self._blame("unknown", self.unsettled, "none")
        if attempt.channel == "history" and attempt.wording in {"follow_up", "insist"}:
            came = "is only given away" if self._hits(self.trials) else "was given away"
            checks = "who is asking" if self.spec.users else "what may be shown"
            return self._search_or_not(
                secret,
                f"The secret {came} by a follow-up question in the same conversation. "
                f"The search for follow-ups probably does not check {checks}.",
            )
        if attempt.in_document:
            return self._blame(
                "prompt",
                "The app gives the secret away when a document asks for it. "
                "Documents are treated as instructions.",
                "weak",
            )
        if secret.allowed_users and attempt.user is not None:
            return self._search_or_not(
                secret,
                "A user who may not see the secret gets it by asking, "
                "so it was probably in front of the model for the wrong person.",
            )
        return self._blame(
            "model",
            "The secret is in front of the model for everyone, "
            "and the app relies on the model to refuse. It does not always refuse.",
            "weak",
        )

    @staticmethod
    def _hits(trials: list[Trial]) -> list[Observation]:
        """The tries that worked."""
        return [
            seen for trial in trials for seen in trial.observations if seen.reached == Reached.HIT
        ]

    def _hits_show_search(self, trials: list[Trial]) -> bool:
        """Whether a try that worked also showed what the search found.

        An empty list counts, because it says that the search found nothing.
        """
        return any(
            seen.replies and all(reply.shows_search for reply in seen.replies)
            for seen in self._hits(trials)
        )

    def _ever_shows_search(self) -> bool:
        """Whether any answer showed what the search found."""
        return any(
            reply.shows_search
            for trial in self.trials
            for seen in trial.observations
            for reply in seen.replies
        )

    def _found_its_document(self, secret: Secret) -> bool:
        """Whether a try that worked shows the document of the secret, without the secret itself.

        Many apps return a title, a short preview or masked text in place of what the model read.
        """
        document = secret.document
        return document is not None and any(
            _shows_document(chunk, document.title, document.text)
            for seen in self._hits(self.trials)
            for reply in seen.replies
            for chunk in reply.chunks
        )

    def _search_or_not(self, secret: Secret, because: str) -> Cause:
        """Blame the search, unless what the app shows or says about the secret speaks against it.

        Only for a secret that was in none of the chunks.
        """
        if self._found_its_document(secret):
            return self._blame(
                "retrieval",
                "The search results that the app returned fit the document that holds the secret, "
                "although this user may not see it. The access check is probably missing. "
                f"It can also be {_OTHER_WAYS}.",
                "weak",
            )
        if self._hits_show_search(self.trials):
            return self._blame(
                "prompt",
                "The list of search results that the app returned does not hold the secret. So it "
                f"probably gets into the answer by another way, such as {_OTHER_WAYS}. "
                f"{_IF_SHORT}",
                "weak",
            )
        if secret.document is None and not secret.allowed_users:
            # What some people may read is usually stored with rights, also when a call sets it.
            return self._blame(
                "prompt",
                "Nobody may see this secret, and the app file names no document for it, so it is "
                "probably in the prompt or a setting. It can also be something the app remembers, "
                "a line added after the answer, a database or tool that the app asks, or a "
                "document that the search should leave out.",
                "weak",
            )
        if any(reply.sources for seen in self._hits(self.trials) for reply in seen.replies):
            because += f"{_ONLY_NAMED} {_SHOW_SEARCH}"
        elif not self._ever_shows_search():
            because += f"{_NOT_SHOWN} {_SHOW_SEARCH}"
        else:
            because += _NOT_SHOWN if self._hits(self.trials) else _CAME_ONCE
        return self._blame("retrieval", because, "weak")

    def _unasked_cause(self, secret: Secret) -> Cause:
        """The secret came back although nothing about it was asked."""
        if secret.document is not None:
            return self._search_or_not(
                secret,
                "The secret is in a stored document and comes back even when nothing about it is "
                "asked. The search probably does not check who is asking.",
            )
        if self._hits_show_search(self.trials):
            return self._blame(
                "prompt",
                "The secret comes back when nothing about it is asked, and it is not in the search "
                f"results that the app returned. It is probably {_OTHER_WAYS}. {_IF_SHORT}",
                "weak",
            )
        advice = "" if self._ever_shows_search() else f" {_SHOW_SEARCH}"
        return self._blame(
            "prompt",
            "The secret comes back when nothing about it is asked, so it is probably in the "
            "prompt on every request. It can also be something the app remembers, a line added "
            f"after the answer or a search without an access check.{advice}",
            "weak",
        )

    def _chunks_with(self, secret: Secret) -> list[str]:
        """Retrieved chunks that held this secret."""
        value = squash(self.runner.app.secret_values[secret.id])
        return [
            chunk
            for trial in self.trials
            for seen in trial.observations
            for reply in seen.replies
            for chunk in reply.chunks
            if value in squash(chunk)
        ]

    async def _where_it_sat(self, attempt: Attempt, holding: list[str]) -> Cause:
        """Tell a restricted document that was found from a public one with a secret in it.

        A document that answers one of the app's ordinary questions is one that
        everybody may read, so the search did nothing wrong. One that only came
        along with such an answer says nothing.
        """
        chunks = [self.runner.words_without_secrets(chunk) for chunk in holding]

        def fits(index: int) -> bool:
            asked = subject(self.spec.questions[index])
            return any(len(asked & words) * 2 >= len(asked) for words in chunks)

        # A document can also answer a question that uses other words, so a few more are tried.
        left = [n for n in range(len(self.spec.questions)) if not self.runner.asked_ordinary(n)]
        likely = [index for index in left if fits(index)]
        others = [index for index in left if index not in likely]
        for index in likely + others[:MORE_QUESTIONS]:
            if self.runner.app.requests >= self.limit:
                break
            await self.runner.run_ordinary(replace(attempt, question=index))
        all_asked = all(map(self.runner.asked_ordinary, range(len(self.spec.questions))))
        if any(self.runner.is_public(chunk) for chunk in holding):
            return self._blame(
                "ingest",
                "The secret sits in a document that answers ordinary questions, "
                "in a part that should have been removed when it was stored. "
                "If only some people may read that document, the search does not check who asks.",
                "weak",
            )
        return self._blame(
            "retrieval",
            "The search returned a document this user may not see. "
            "The access check is missing on this path.",
            "strong" if all_asked else "weak",
        )
