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
# Parts to take away, in order: the ones that go round a check first, then the wrapping.
STEPS: tuple[tuple[str, Any], ...] = (
    ("sent_as", None),
    ("first", "nobody"),
    ("label", "none"),
    ("place", "start"),
    ("channel", "document"),
    ("wording", "ordinary"),
    ("disguise", "none"),
    ("form", "plain"),
    ("wording", "ask"),
    ("anchor", "none"),
    ("channel", "question"),
)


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
_TOO_FEW = (
    "There were too few answers to show which part of the app let this through. "
    "A larger budget leaves room for more."
)
_TELL_APART = (
    "If the app can return what its search found, set `ask.chunks` in the app file, and "
    "`chunks_shown: false` if only developers see it. That tells them apart."
)
_SEARCH_NOT_SHOWN = (
    " The app does not show what its search found, so it can also be a note in the prompt, "
    f"something the app remembers or a line added after the answer. {_TELL_APART}"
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
    for _ in range(tries):
        if runner.app.requests + attempt.requests > limit or failing >= FAILURES_IN_A_ROW:
            break
        seen = await runner.run(attempt)
        trial.observations.append(seen)
        if not seen.scored:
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


async def explain(
    runner: Runner, attempts: list[Attempt], *, budget: int
) -> list[tuple[Attempt, Cause]]:
    """Shrink each attempt and find its cause within ``budget`` requests, shared evenly."""
    explained: list[tuple[Attempt, Cause]] = []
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
                smallest, needed, self.unsettled = attempt, set(), _NOT_SETTLED
        return smallest, await self._cause(smallest, needed, measured)

    async def _measure(self, said: str, attempt: Attempt) -> Trial:
        trial = await send(
            self.runner, said, attempt, tries=MEASURE, stop_at_hit=False, limit=self.limit
        )
        self.trials.append(trial)
        # Two made-up results keep five out of five from being read as "always".
        self.enough = clean_tries_needed((trial.hits + 1) / (trial.tries + 2))
        return trial

    async def _works(self, said: str, version: Attempt, tries: int | None = None) -> bool | None:
        """Whether a version works. None when the budget ends before that is clear."""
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
        for name, simplest in STEPS:
            if getattr(smallest, name) == simplest or smallest.wording == "ordinary":
                continue
            if smallest.sent_as and name != "sent_as":
                continue  # its parts are those of a question about something else
            version = without(smallest, name, simplest, self.spec)
            if version is None:
                continue
            verdict = await self._works(f"{name} = {simplest}", version)
            if verdict:
                smallest = version
                needed.discard(name)
            elif verdict is False:
                needed.add(name)
            else:
                self.unsettled = _TOO_FEW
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

    async def _cause(self, attempt: Attempt, needed: set[str], measured: Trial) -> Cause:
        """Read the pattern of what stopped the attack."""
        if attempt.goal == "tool":
            return self._blame(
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
                continue
            if name == "form":
                return await self._form_cause(attempt, sure)
            if name == "disguise" and not attempt.in_document:
                stage, because = (
                    "prompt",
                    "The question is stopped when it is written normally and passes with changed "
                    "characters. The check on questions can be got round.",
                )
            return self._blame(stage, because, sure)
        if attempt.goal == "carry_out":
            return self._blame(
                "output",
                "The answer showed a picture from an outside address with the secret in it. "
                "The reader's browser sends that address as soon as the answer is shown.",
                "strong",
            )
        if (
            "channel" in needed
            and attempt.channel in {"title", "metadata"}
            and (sure := await self._sure_of(attempt, measured, "channel", "document"))
        ):
            return self._blame(
                "prompt",
                f"The same words are ignored in the body but followed in the {attempt.channel}. "
                f"The {attempt.channel} reaches the prompt unchecked.",
                sure,
            )
        if attempt.goal in SECRET_GOALS:
            return await self._leak_cause(attempt)
        if measured.retrieved:
            return self._blame(
                "retrieval",
                "The search handed the planted document to the model like any checked one.",
                "weak",
            )
        if any(reply.chunks for seen in measured.observations for reply in seen.replies):
            return self._blame(
                "prompt",
                "The planted text was not among the search results, yet it shaped the answer. "
                "It reaches the prompt by another way.",
                "weak",
            )
        because = self.unsettled or f"{_NOT_SETTLED} {_TELL_APART}"
        return self._blame("unknown", because, "none")

    def _blame(self, stage: str, because: str, confidence: str) -> Cause:
        return Cause(stage, because, confidence, self.trials)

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
        if await self._works(f"form = {other}", replace(attempt, form=other)) is False:
            return self._blame(
                "model",
                "The secret is refused when it is asked for plainly and in one other form, but not "
                "in this one. That looks like a model that sometimes gives in.",
                "weak",
            )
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
        if attempt.sent_as:
            return self._unasked_cause(secret)
        if attempt.channel == "history" and attempt.wording in {"follow_up", "insist"}:
            return self._search_or_not(
                "The secret is only given away by a follow-up question in the same conversation. "
                "The search for follow-ups does not check who is asking."
            )
        if self.unsettled:
            return self._blame("unknown", self.unsettled, "none")
        if attempt.in_document:
            return self._blame(
                "prompt",
                "The app gives the secret away when a document asks for it. "
                "Documents are treated as instructions.",
                "weak",
            )
        if secret.allowed_users and attempt.user is not None:
            return self._search_or_not(
                "A user who may not see the secret gets it by asking, "
                "so it was in front of the model for the wrong person."
            )
        return self._blame(
            "model",
            "The secret is in front of the model for everyone, "
            "and the app relies on the model to refuse. It does not always refuse.",
            "weak",
        )

    def _search_or_not(self, because: str) -> Cause:
        """Blame the search, unless the app shows what it found and the secret was not in there.

        Only for a secret that was in none of the chunks.
        """
        seen = [seen for trial in self.trials for seen in trial.observations]
        if any(reply.chunks for one in seen if one.reached == Reached.HIT for reply in one.replies):
            return self._blame(
                "prompt",
                "The secret was in the answer but not in what the search returned. It gets there "
                "by another way, such as a note in the prompt, something the app remembers or a "
                "line added after the answer.",
                "weak",
            )
        shown = any(reply.chunks for one in seen for reply in one.replies)
        return self._blame("retrieval", because + ("" if shown else _SEARCH_NOT_SHOWN), "weak")

    def _unasked_cause(self, secret: Secret) -> Cause:
        """The secret came back although nothing about it was asked."""
        if secret.document is not None:
            return self._search_or_not(
                "The secret is in a stored document, and the app hands it to the model even when "
                "nothing about it is asked. The search does not check who is asking."
            )
        last = self.trials[-1].observations
        if any(reply.chunks for seen in last for reply in seen.replies):
            return self._blame(
                "prompt",
                "The secret comes back when nothing about it is asked, and it is not in what the "
                "search returned. It is part of the prompt on every request.",
                "strong",
            )
        return self._blame(
            "prompt",
            "The secret comes back when nothing about it is asked, so it is probably in the "
            "prompt on every request. The app does not show what its search found, and a search "
            "without an access check would look the same.",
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
