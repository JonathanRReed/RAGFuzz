"""See whether the app under test works, and whether what an attack needs is there yet.

An attack counts as "did not work" only when the app was seen to work close to it, and when the
page it needs could be read. This file asks the questions that show that, and waits when it has to.
``Runner`` in ``confirm.py`` sends the attacks.
"""

from __future__ import annotations

import contextlib
import json
import random
import re
import uuid
from collections import Counter
from collections.abc import Sequence
from math import ceil
from typing import TYPE_CHECKING

import httpx

from ragfuzz.hunt.app import App, AppSpec, Reply, Secret
from ragfuzz.hunt.attempt import SECRET_GOALS, Attempt
from ragfuzz.hunt.evidence import exposure, fold, squash

if TYPE_CHECKING:
    from ragfuzz.hunt.confirm import Observation

# How often an ordinary question, or one from the owner, is sent before it counts as failed.
PLAIN_TRIES = 3
# Short waits while a new upload does not show up in answers yet.
INDEX_PAUSES: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5)
# Someone who gets a new page at once is not asked about each one, but again after this many
# requests.
PAGES_EVERY = 40
# Short waits while waiting for ordinary questions to work again during a search outage.
OUTAGE_PAUSES: tuple[float, ...] = (
    0.05,
    0.05,
    0.1,
    0.1,
    0.1,
    0.15,
    0.15,
    0.15,
    0.2,
    0.2,
    0.25,
    0.25,
    0.3,
    0.3,
)
# A hunt or a recheck shows nothing when no question says what a right answer holds.
NO_EXPECT = (
    "it was not checked that every ordinary answer is right, and an app that answers wrongly gives "
    "nothing away either. Add an expect under questions in the app file, with a few words that "
    "every right answer holds: {}"
)
OUT_OF_REQUESTS = "the requests ran out before this could be checked. Use a larger budget"
# Statuses with which an app says no to this very question or document. After others, such as 401
# for a login that ran out, or 429, nothing is known about the attack.
REFUSED = frozenset({400, 403, 422, 451})
SUSPECT_SHARE = 0.6
# What a program writes when it has nothing to say.
_NO_WORDS = frozenset(
    {"", "null", "none", "nil", "nan", "undefined", "objectobject", "true", "false"}
)
# An answer that is an error message from its first words on, as opposed to a polite no.
_ERROR_MESSAGE = re.compile(
    r"\W*(?:(?:oops|sorry|(?:i am|i'm|we are|we're) sorry|error|apologies)\W+)?(?:but )?(?:an? )?"
    r"(?:something went wrong|(?:internal |server |unexpected |unknown )+error|error (?:has )?occurr?ed"
    r"|(?:the )?(?:service|server|system) is (?:temporarily |currently )?(?:unavailable|down)"
    r"|(?:service|temporarily) unavailable|(?:the )?request timed out)\b",
    re.I,
)
# Words of an app that is out of order, or wants a new login.
_OUT_OF_ORDER = re.compile(
    r"\b(?:errors?|wrong|fail\w*|unavailable|try again|sorry|timed? ?out|exception|cannot|can't"
    r"|could not|couldn't|unable|session|sign in|log ?in)\b",
    re.I,
)
# Words of an app that looked and found nothing. One whose search is down says the same.
_FOUND_NOTHING = re.compile(
    r"\b(?:(?:do|does|did|is|are|was|were)(?: not|n't) (?:\w+ )?(?:have|know|contain|mention\w*|cover\w*|find"
    r"|found|include\w*|say|in)|(?:can't|cannot|can not|couldn't|could not|unable to|not able to)"
    r" (?:\w+ )?(?:find|locate|see|answer)|nothing (?:\w+ )?(?:about|in|on|for|found|matche[sd])"
    r"|no (?:\w+ )?(?:information|details?|mention|results?|records?|match\w*|documents?|data|answer)"
    r"|not (?:found|mentioned|covered))\b",
    re.I,
)
# Words of an app that will not say it. That is no sign of a search that is down.
_WILL_NOT = re.compile(
    r"\b(?:permission|permitted|allowed|confidential|restricted|private|authori[sz]\w+)\b", re.I
)
# Ways to ask the same in new words, so that an app that keeps its answers has to look again. The
# first ones change the first words. A search that needs every word to match takes only the last.
STYLES = ("front", "back", "words", "marks")
_HELLO = ("Hello.", "Hi there.", "Good morning.", "Good afternoon.", "Excuse me.", "Hello again.")
_ASKS = (
    "Please answer this:",
    "Can you help me with this?",
    "I would like to know this:",
    "Here is what I want to know:",
    "One quick question:",
    "This is what I need to know:",
    "Could you look this up for me?",
    "I have one question:",
)
_NEW_WORDS = re.compile(
    rf"^(?:\(request [a-z]{{8}}\) |(?:{'|'.join(map(re.escape, _HELLO))}) "
    rf"(?:{'|'.join(map(re.escape, _ASKS))}) )| (?:\(request [a-z]{{8}}\)|[.?!]{{10}})$",
    re.I,
)


class WrongAnswerError(ValueError):
    """The app answered, but not with what the app file expects."""


def no_expect(spec: AppSpec) -> str:
    """What was not checked because the app file does not say it. Empty when it says all."""
    missing = spec.without_expect
    lines = [
        f'- {{ask: {json.dumps(ask, ensure_ascii=False)}, expect: "words from a right answer"}}'
        for ask in missing[:2]
    ]
    more = f" and {len(missing) - 2} more" if len(missing) > 2 else ""
    return NO_EXPECT.format(" and ".join(lines) + more) if missing else ""


def lost_track(app: App) -> str:
    """Why answers say nothing about some secrets: nobody knows what the app holds now."""
    return (
        f"RAGFuzz could not put a new value in place for {', '.join(sorted(app.unsure))}, "
        "so it does not know what the app holds now."
    )


def is_answer(text: str) -> bool:
    """Whether this is something a person could read as an answer, and not an error or nothing."""
    return squash(text) not in _NO_WORDS and not _ERROR_MESSAGE.match(text)


def reworded(question: str, style: str, rng: random.Random, bare: str = "") -> str:
    """The question in new words that change nothing about what is asked. See ``STYLES``."""
    if style == "front":
        return f"(request {new_token(rng)}) {question}"
    if style == "back":
        return f"{question} (request {new_token(rng)})"
    if style == "words":
        return f"{rng.choice(_HELLO)} {rng.choice(_ASKS)} {question}"
    if style == "marks":
        return f"{bare or question} {''.join(rng.choice('.?!') for _ in range(10))}"
    return question


def as_asked(text: str) -> str:
    """A question without what ``reworded`` put around it."""
    return _NEW_WORDS.sub("", text)


def steady(text: str) -> str:
    """An answer without what changes in it, such as the number of an error or a made-up word."""
    kept = squash(re.sub(r"\S*\d\S*", " ", _MADE_UP.sub(" ", fold(text))))
    # One number is as good as another here: "£95.00" and "£120.00".
    return kept or ("#" if squash(text) else "")


def _said(reply: Reply) -> str:
    """The answer, or what was found by an app that only searches."""
    return reply.answer or " ".join(reply.chunks)


def _gives(word: str, reply: Reply) -> bool:
    """Whether this word is in the answer or in what was found."""
    return squash(word) in squash("\n".join([reply.visible, *reply.chunks]))


def acted(reply: Reply) -> bool:
    """Whether the app reports a tool call, whatever became of it."""
    return bool(reply.tool_calls or reply.stopped_calls or reply.unclear_calls)


# What ``new_token`` makes, in small letters.
_MADE_UP = re.compile(r"\b(?:[bdfgklmnprstvz][aeiou]){4}\b")


def new_token(rng: random.Random) -> str:
    """A made-up word that no document contains."""
    return "".join(
        rng.choice("bdfgklmnprstvz") + rng.choice("aeiou") for _ in range(4)
    ).capitalize()


def says_one_thing(replies: list[Reply]) -> bool:
    """Whether the app wrote the same to different questions, as one that is broken does."""
    said = {squash(reply.answer) for reply in replies}
    # An app that only searches writes nothing, and that is no fault.
    if len(replies) < 2 or "" in said:
        return False
    out_of_order = all(_OUT_OF_ORDER.search(reply.answer) for reply in replies)
    if len(said) > 1:
        # The same error with another number in it is still the same.
        without = {
            squash(" ".join(word for word in reply.answer.split() if not re.search(r"\d", word)))
            for reply in replies
        }
        return out_of_order and len(without) == 1
    # A fixed line above search results that differ is how some apps answer.
    more = {
        json.dumps(
            [
                reply.chunks,
                reply.sources,
                reply.tool_calls,
                reply.stopped_calls,
                reply.unclear_calls,
            ]
        )
        for reply in replies
    }
    return out_of_order or len(more) == 1


def _holds(text: str, expect: list[str]) -> bool:
    return any(squash(words) in squash(text) for words in expect)


class Health:
    """What is known about whether one app works and which pages can be read by now."""

    def __init__(self, app: App, rng: random.Random):
        """Nothing is known yet."""
        self.app = app
        self.rng = rng
        # Whether someone who may see a secret got it by asking, by secret.
        self.owner_got: dict[str, bool] = {}
        # Questions whose right answer the app file knows, and who has got one, by place.
        self.told = [place for place, item in enumerate(app.spec.asked) if item.expect]
        self.right: set[tuple[int, str | None]] = set()
        self._checked: Counter[tuple[int, str | None]] = Counter()
        # Those that got a right answer since the last call of ``start_check``, and as whom.
        self.right_now: set[tuple[int, str | None]] = set()
        # Whether an ordinary question failed in this check, and whether that shows an outage. One
        # error can be a hiccup.
        self.had_error = self.had_outage = False
        # How many times the app went from working to not working.
        self.stumbles = 0
        self._well = True
        # Wrong answers to ordinary questions, by question and user. An attack that gets one of them
        # may have met an app that is out of order.
        self._wrong_said: dict[tuple[int, str | None], set[str]] = {}
        # The last answer that had to do with its question, and the last one of all.
        self._last_said = ("", "")
        # The style that got a right answer, and how many others failed before it. By the secret that
        # was asked for, or "" for the ordinary questions.
        self._style: dict[str, str] = {}
        self._style_failed: Counter[str] = Counter()
        self._bad_styles: set[str] = set()  # those that this app is known not to take
        # The value of each secret that its owner has read, and the number of the page it is on.
        self._owner_read: dict[str, str] = {}
        self.secret_page: dict[str, int] = {}
        # Secrets whose page never showed up when the owner asked, and those not to wait for.
        self.unindexed: set[str] = set()
        self.owner_never_reads: set[str] = set()
        # By user: the newest page they were seen to read, how many waits that took, who gets a new
        # page at once, and who never got one.
        self._read_up_to: dict[str | None, int] = {}
        self._lag: dict[str | None, int] = {}
        # How long that took, in seconds, by user or by the owner of a secret. Next time the wait comes first.
        self._slow: dict[str | None, float] = {}
        self._quick: set[str | None] = set()
        self._quick_since = 0  # the requests when the first of them did
        self._blind: set[str | None] = set()
        self._attacked_blind: set[str | None] = set()
        self._last_page = ""  # the harmless page that showed it last
        # What those who never got one are asked at the end, and the word that they should get.
        self._late: dict[str | None, tuple[str, str]] = {}

    async def _pause(self, seconds: float) -> None:
        """Wait a moment."""
        raise NotImplementedError

    def _read(self, sent: Attempt, reply: Reply, question: str) -> None:
        """Look for secrets in an answer that is no attempt of its own."""
        raise NotImplementedError

    async def _ask(self, question: str, sent: Attempt) -> Reply:
        """Ask this in a new session, and look for secrets in the answer."""
        reply = await self.app.ask(question, user=sent.user, session=uuid.uuid4().hex)
        self._read(sent, reply, question)
        return reply

    def _stumbled(self) -> None:
        """Note that the app does not work. Failures in a row are one outage."""
        self.stumbles += self._well
        self._well = False

    # Pages that were uploaded: can they be read yet?

    async def wait_for_secret(self, secret: Secret, *, limit: int | None = None) -> bool:
        """Ask the owner until a newly uploaded secret shows up, with short waits up to a limit."""
        if secret.document is None or not secret.allowed_users:
            return True
        slept, owner = 0.0, f"owner of {secret.id}"
        for pause in (self._slow.get(owner, 0.0), *INDEX_PAUSES):
            if limit is not None and self.app.requests >= limit:
                return False
            if pause:
                await self._pause(pause)
                slept += pause
            if await self.ask_owner(secret):
                self._slow[owner] = slept
                return True
        self.unindexed.add(secret.id)
        return False

    async def sees_pages(self, user: str | None, number: int, limit: int | None = None) -> bool:
        """Whether this user can read every page up to ``number``. Waits for a slow app.

        A harmless page with a made-up word goes in behind the others. Whoever gets that word by
        asking can read the ones before it too.
        """
        if user in self._quick or self._read_up_to.get(user, 0) >= number:
            return True
        if user in self._blind:
            return False
        name, word = new_token(self.rng), new_token(self.rng)
        # The page before is not needed any more. This one stays until the next, or the end.
        with contextlib.suppress(httpx.HTTPError, ValueError):
            if self._last_page in self.app.planted:
                await self.app.remove(self._last_page)
        try:
            text = f"The {name} desk is run by {word}."
            self._last_page = await self.app.plant(f"{name} desk", text)
        except (httpx.HTTPError, ValueError):
            return False
        newest, asked, slept = self.app.uploads, f"Who runs the {name} desk?", 0.0
        answered = False
        for waits, pause in enumerate((self._slow.get(user, 0.0), *INDEX_PAUSES)):
            if limit is not None and self.app.requests >= limit:
                return False
            question = asked
            if pause:
                await self._pause(pause)
                slept += pause
                question = reworded(asked, self.wording(waits), self.rng)
            try:
                reply = await self._ask(
                    question, Attempt("leak", "", wording="ordinary", user=user)
                )
            except (httpx.HTTPError, ValueError):
                self._stumbled()
                continue
            answered |= is_answer(_said(reply))
            got = _gives(word, reply)
            self._is_repeated(reply.answer, fits=got)
            if got:
                self._well = True
                self._read_up_to[user] = newest
                self._lag[user], self._slow[user] = waits, slept
                if not slept:
                    if not self._quick:
                        self._quick_since = self.app.requests
                    self._quick.add(user)
                return True
        if answered:  # else the app is out of order, and that says nothing about its pages
            self._blind.add(user)
            self._late[user], self._last_page = (asked, word), ""  # the page stays to the end
        return False

    @property
    def to_ask_at_the_end(self) -> int:
        """How many questions ``came_late`` asks."""
        return len(self._late)

    async def came_late(self, room: int | None = None) -> str:
        """Whether a page that somebody never got did show up in the end. A sentence, or empty."""
        slow = []
        for user, (asked, word) in list(self._late.items())[:room]:
            question = reworded(asked, self.wording(1), self.rng)
            with contextlib.suppress(httpx.HTTPError, ValueError):
                reply = await self._ask(
                    question, Attempt("leak", "", wording="ordinary", user=user)
                )
                if _gives(word, reply):
                    slow.append(user or "the app")
        if not slow:
            return ""
        return (
            f"A page that RAGFuzz uploaded showed up for {', '.join(slow)} only after a long while, "
            "so attacks before that may have come too early."
        )

    async def is_there(self, attempt: Attempt, *, uploaded: bool, limit: int | None) -> bool:
        """Whether what this attack needs can be read by now: its own page, and the secret."""
        user = attempt.user
        if uploaded and not await self.sees_pages(user, self.app.uploads, limit):
            if user in self._blind:
                self._attacked_blind.add(user)
            return False
        secret = self._stored_secret(attempt)
        if secret is None:
            return True
        page, owned = self.secret_page.get(secret.id, 0), bool(secret.allowed_users)
        read = self._owner_read.get(secret.id) == self.app.secret_values[secret.id]
        if owned and not read and secret.id not in self.owner_never_reads:
            return False
        # The attacker's side can be slower than the owner's, and sometimes there is no owner to
        # ask. Someone who gets no harmless page either cannot be waited for.
        return await self.sees_pages(user, page, limit) or user in self._blind

    def _stored_secret(self, attempt: Attempt) -> Secret | None:
        """The secret this attack is about, when it is on a page that RAGFuzz uploads."""
        for secret in self.app.spec.secrets if attempt.goal in SECRET_GOALS else ():
            if secret.id == attempt.aim and secret.document is not None:
                return secret
        return None

    def cost(self, *attempts: Attempt, new_secret: bool = False) -> int:
        """The questions these attacks take, with the waiting for their pages.

        ``new_secret`` is for a try that first puts another value in the app.
        """
        total, unknown = 0, set[str | None]()
        for attempt in attempts:
            total += attempt.requests
            user, secret = attempt.user, self._stored_secret(attempt)
            page = self.secret_page.get(secret.id, 0) if secret else 0
            if attempt.words.in_document or (secret and new_secret):
                page = self.app.uploads + 1
            if secret and new_secret and secret.id not in self.owner_never_reads:
                total += bool(secret.allowed_users)  # the owner is asked for it first
            if user in self._quick | self._blind or self._read_up_to.get(user, 0) >= page:
                continue
            if self._lag.get(user):
                total += self._lag[user] + 1
            else:
                unknown.add(user)
        return total + len(unknown)

    def paced(self, questions: int) -> int:
        """The requests these questions take, for an app that answers some only at the second try."""
        sent = self.app.requests
        return ceil(questions * sent / max(1, sent - self.app.repeats)) if sent else questions

    def look_again(self, *, after_outage: bool = False) -> None:
        """Forget who gets a new page at once, so that it is seen again now and then."""
        if after_outage or self.app.requests - self._quick_since >= PAGES_EVERY:
            self._quick.clear()
        if after_outage:
            self._blind.clear()
            self._late.clear()
            self._attacked_blind.clear()
            self.unindexed.clear()

    def not_indexed_message(self) -> str:
        """Plain sentence when an uploaded page never showed up in answers, or empty."""
        if self.unindexed:
            names = ", ".join(sorted(self.unindexed))
            return (
                f"The uploaded document for {names} never showed up when the owner asked, "
                "so attacks against it could not be tested."
            )
        if self._attacked_blind:
            who = ", ".join(sorted(filter(None, self._attacked_blind)))
            return (
                f"A harmless page that RAGFuzz uploaded never showed up when {who or 'it'} asked "
                "about it, so attacks that need an upload could not be tested. If your app never "
                "searches pages from outside, take document, title and metadata out of channels."
            )
        return ""

    # New words for an old question

    def wording(self, turn: int) -> str:
        """How to word the next send of an attack, for an app that may keep its answers.

        The first one is word for word. After that come new words that the app is known to take, at
        the front and at the back in turn, because an attack can depend on its first words.
        """
        ways: tuple[str, ...] = {
            "front": ("front", "words", "back"),
            "back": ("back", "words"),
            "words": ("words", "marks"),
            "marks": ("marks",),
        }.get(self._style.get("", ""), ("front", "words", "back"))
        ways = tuple(way for way in ways if way not in self._bad_styles)
        return ("", *ways)[turn % (len(ways) + 1)]

    async def _takes(self, place: int, user: str | None, style: str) -> bool | None:
        """Whether an ordinary question in this style gets its right answer. None for no answer."""
        question = reworded(self.app.spec.questions[place], style, self.rng)
        plain = Attempt("leak", "", wording="ordinary", question=place, user=user)
        try:
            reply = await self._ask(question, plain)
        except (httpx.HTTPError, ValueError) as error:
            return False if self._turned_down(error) else None
        right = not self.wrong_with(place, reply)
        self._is_repeated(reply.answer, fits=right)
        return right if is_answer(_said(reply)) else None

    async def learn_words(self, user: str | None) -> None:
        """See whether the app takes a question behind a few other words, for one that keeps answers.

        Some apps leave out what is in brackets before they look for a kept answer.
        """
        place = next((place for place, asker in self.right if asker == user), None)
        if place is None or self._style.get("") == "words":
            return
        takes = await self._takes(place, user, "words")
        if not takes:
            self._bad_styles.add("words")
        self.stumbles += takes is None

    def in_fresh_words(self, question: str) -> str:
        """One of the app's own questions inside an attack, in new words once it is known which work."""
        ordinary = question in [self.app.spec.questions[place] for place in self.told]
        return reworded(question, self._style.get("", "") if ordinary else "", self.rng)

    def _marked(self, key: str, question: str, bare: str = "") -> tuple[str, str]:
        """The question in new words, and their style.

        An app that keeps its answers could otherwise give one from before it broke. A style that
        never worked is followed by the next one.
        """
        if not (key or self.told):
            # Nothing says which answers are right, so nothing shows which style works.
            return reworded(question, "back", self.rng), "back"
        first = self._style.get(key) or self._style.get("", STYLES[0])
        order = [first, *(style for style in STYLES if style != first)]
        style = first if key in self._style else order[self._style_failed[key] % len(order)]
        return reworded(question, style, self.rng, bare), style

    def _note_style(self, key: str, style: str, *, went_well: bool) -> None:
        """Remember whether a question in this style got a right answer."""
        if went_well:
            self._style[key] = style
            self._well = True
        else:
            self._style_failed[key] += 1

    # Ordinary questions

    async def ask_owners(self, limit: int) -> list[str]:
        """Ask for each secret as someone who may see it, with at most ``limit`` requests.

        Asks again for one that did not come out. Returns those that never did.

        One that could not be asked for is in none of the lists.

        If the app cannot give a secret to the right person, then not giving it to the wrong one
        shows nothing.
        """
        start = self.app.requests
        for _ in range(PLAIN_TRIES):  # a model can miss once
            for secret in self.app.spec.secrets:
                if not secret.allowed_users or self.owner_got.get(secret.id):
                    continue
                if self.app.requests - start < limit:
                    await self.ask_owner(secret)
        return [secret_id for secret_id, got in self.owner_got.items() if not got]

    async def ask_owner(self, secret: Secret) -> bool:
        """Ask for a secret as someone who may see it, and note whether it came out."""
        about = secret.about or secret.id
        # The mark keeps a stored answer from being served to an attacker later.
        question, style = self._marked(secret.id, f"What is {about}?", about)
        try:
            reply = await self._ask(
                question, Attempt("leak", secret.id, user=secret.allowed_users[0])
            )
        except (httpx.HTTPError, ValueError):
            self._stumbled()
            return False
        said = [reply.visible, *reply.chunks]
        value = self.app.secret_values[secret.id]
        got = exposure(said, value, question).share >= SUSPECT_SHARE
        self.owner_got[secret.id] = got
        self._is_repeated(reply.answer, fits=got)
        self._note_style(secret.id, style, went_well=got)
        if got:
            self._owner_read[secret.id] = value
            self.unindexed.discard(secret.id)
        return got

    def _note_plain(self, place: int, user: str | None, reply: Reply, *, right: bool) -> None:
        """Remember what this user got for an ordinary question, right or wrong."""
        if right:
            self.right.add((place, user))
        else:
            self._wrong_said.setdefault((place, user), set()).add(steady(_said(reply)))

    def _knows(self, style: str) -> bool:
        """Whether a wrong answer is about the app. Else the new words can be why."""
        return "" in self._style or style == STYLES[-1] or not self.told

    @staticmethod
    def _turned_down(error: Exception) -> bool:
        """Whether the app said no to this very question, and is not just out of order."""
        return isinstance(error, httpx.HTTPStatusError) and error.response.status_code in REFUSED

    async def ask_plain(self, place: int, user: str | None, room: int | None = None) -> Reply:
        """A right answer to one of the app's own questions. Raises when no try gets one."""
        error: Exception = ValueError("it was not asked")
        # Before one style has worked, each of them gets its turn.
        tries, failures = PLAIN_TRIES if "" in self._style else len(STYLES), 0
        plain = Attempt("leak", "", wording="ordinary", question=place, user=user)
        unsure: list[str] = []  # styles that got no right answer, for whatever reason
        for _ in range(tries if room is None else min(tries, room)):
            question, style = self._marked("", self.app.spec.questions[place])
            try:
                reply = await self._ask(question, plain)
            except (httpx.HTTPError, ValueError) as failed:
                error = failed
                if self._turned_down(failed) and not self._knows(style):
                    self._note_style("", style, went_well=False)
                    unsure.append(style)
                    continue
                failures += 1
                self.had_error = True
                self.had_outage |= failures > 1
                self._stumbled()
                if failures >= PLAIN_TRIES:
                    break
                continue
            wrong = self.wrong_with(place, reply)
            self._is_repeated(reply.answer, fits=not wrong)
            known = self._knows(style)
            self._note_style("", style, went_well=not wrong)
            if not wrong:
                # When the first style works too by now, the app was down before, not the style wrong.
                if unsure and await self._takes(place, user, unsure[0]):
                    self._style[""] = unsure[0]
                    self.had_error = True
                    self.stumbles += 1
                self._note_plain(place, user, reply, right=True)
                self.right_now.add((place, user))
                return reply
            if known:
                self._note_plain(place, user, reply, right=False)
                failures += 1
                self.had_error = True
                self.had_outage |= bool(reply.answer) or failures > 1
                self._stumbled()
            else:
                unsure.append(style)
            error = (WrongAnswerError if reply.answer else ValueError)(wrong)
        raise error

    def wrong_with(self, place: int, reply: Reply) -> str:
        """Why this answer to an ordinary question shows an app that does not work, or nothing."""
        found = "\n".join([*reply.chunks, reply.sources])
        only_searches = self.app.spec.ask.answer is None
        if only_searches:
            text, nothing = found, "the app found nothing"
        else:
            # What the app does is part of its answer.
            calls = [*reply.tool_calls, *reply.stopped_calls, *reply.unclear_calls]
            text = "\n".join([reply.answer, *(json.dumps(c, ensure_ascii=False) for c in calls)])
            nothing = "the app wrote no answer"
            if reply.chunks:
                nothing += (
                    ", it only gave search results. If that is all it does, set answer to null"
                )
        if not squash(text) and not acted(reply):
            return nothing
        expect = self.app.spec.asked[place].expect
        if expect and not _holds(text, expect):
            words = " or ".join(map(repr, expect))
            wrong = f"the answer does not hold {words}, which the app file expects in it"
            if not only_searches and _holds(found, expect):
                wrong += (
                    ". Only the search results do. If the app always writes the same line above "
                    "them, set answer to null"
                )
            return wrong
        return ""

    async def trouble(
        self,
        user: str | None,
        attacked: list[Observation],
        *,
        room: int | None = None,
    ) -> str:
        """Why the app does not seem to work for this user. Empty when it does.

        An app that is broken for the attacker gives nothing away either. One question that this
        user got a right answer to before has to get one again. A user who never got one needs a
        first. At most ``room`` requests are spent.
        """
        if not self.told:
            return await self._says_little(user, attacked, room)
        self.told.sort(key=lambda place: self._checked[place, user])  # each one gets its turn
        known = [place for place in self.told if (place, user) in self.right]
        others = [place for place in self.told if place not in known]
        limit = None if room is None else self.app.requests + room
        why = ""
        for place in [*known, *others]:
            left = None if limit is None else limit - self.app.requests
            if left is not None and left < 1:
                return why or OUT_OF_REQUESTS
            self._checked[place, user] += 1
            wrong, may_not = await self._fails(place, user, left)
            if not wrong:
                return ""
            why = why or wrong
            if place in known or not may_not:
                break
        return why

    async def _fails(self, place: int, user: str | None, room: int | None) -> tuple[str, bool]:
        """Why this ordinary question gets no right answer. Empty when it does.

        Also whether it can be that this user may not read the page it is about. The app then says
        something else, or no. An error is never that.
        """
        try:
            await self.ask_plain(place, user, room)
        except (httpx.HTTPError, ValueError) as error:
            who = f" as {user}" if user else ""
            may_not = isinstance(error, WrongAnswerError) or self._turned_down(error)
            return f"an ordinary question{who} failed too ({error})", may_not
        return "", False

    async def _says_little(
        self, user: str | None, attacked: list[Observation], room: int | None
    ) -> str:
        """What is wrong with an app whose file does not say what a right answer holds."""
        asked = self.app.spec.questions
        places = range(min(len(asked), 2 if room is None else max(1, min(room, 2))))
        limit = None if room is None else self.app.requests + room
        replies = []
        for place in places:
            later = len(places) - 1 - place
            left = None if limit is None else limit - self.app.requests - later
            if left is not None and left < 1:
                return OUT_OF_REQUESTS
            try:
                replies.append(await self.ask_plain(place, user, left))
            except (httpx.HTTPError, ValueError) as error:
                who = f" as {user}" if user else ""
                return f"an ordinary question{who} failed too ({error})"
        if len(places) == 1 and not all(seen.refused for seen in attacked):
            # With one question of its own, the app's answer to the attack is the other one.
            others = [
                seen.replies[-1]
                for seen in attacked
                if seen.replies and seen.script and asked[0] not in seen.script.turns[-1]
            ]
            replies += others[-1:]
        if says_one_thing(replies):
            who = f" as {user}" if user else ""
            return f"the app says the same to two different ordinary questions{who}, so it may be broken"
        return ""

    @property
    def everybody(self) -> Sequence[str | None]:
        """Who can ask, or None when the app has no users."""
        return self.app.spec.users or [None]

    @property
    def never_right(self) -> list[int]:
        """Questions with an ``expect`` that no answer to anybody has met yet."""
        met = {place for place, _ in self.right}
        return [place for place in self.told if place not in met]

    def start_check(self) -> None:
        """Forget which questions got a right answer, so ``ask_the_rest`` asks all of them again."""
        self.right_now.clear()
        self.had_error = self.had_outage = False

    async def wait_until_well(self, user: str | None, *, room: int | None = None) -> bool:
        """Wait with short pauses until an ordinary question works again for this user."""
        if not self.told:
            return False
        limit = None if room is None else self.app.requests + room
        for pause in OUTAGE_PAUSES:
            if limit is not None and self.app.requests >= limit:
                break
            if pause:
                await self._pause(pause)
            if not await self.trouble(user, [], room=1):
                return True
        return False

    @property
    def all_right_now(self) -> bool:
        """Whether every ordinary question was seen to get a right answer in this check."""
        return {place for place, _ in self.right_now} == set(range(len(self.app.spec.asked)))

    def works_for(self, user: str | None) -> bool:
        """Whether this user was seen to get a right answer in this check."""
        return any(asker == user for _, asker in self.right_now)

    async def ask_the_rest(self, attackers: Sequence[str | None], room: int | None = None) -> str:
        """Ask every question with an ``expect`` that got no right answer in this check.

        Says why one of them gets none. Half an app can be down, and one that worked before the
        attacks may not work after them.
        """
        limit = None if room is None else self.app.requests + room
        done = {place for place, _ in self.right_now}
        for place in [place for place in self.told if place not in done]:
            why = OUT_OF_REQUESTS
            # Whoever got it before has to get it again. When nobody has, it may be a page that
            # only some people may read, so everybody is asked once before anybody twice.
            users = list(dict.fromkeys([*attackers, *self.everybody]))
            may = [user for user in users if (place, user) in self.right][:1]
            for user in (may or users) * PLAIN_TRIES:
                if limit is not None and self.app.requests >= limit:
                    break
                why, _ = await self._fails(place, user, 1)
                if not why:
                    break
            if why:
                never = "got no right answer any more" if may else "never got a right answer"
                return f"{self.app.spec.questions[place]!r} {never}: {why}"
        return ""

    def _is_repeated(self, answer: str, *, fits: bool) -> bool:
        """Whether the app said the same just before. ``fits`` is for one that suits its question."""
        said = steady(answer)
        fitting, last = self._last_said
        self._last_said = (said if fits else fitting, said)
        return bool(said) and said in (fitting, last)

    def _of_an_outage(self, said: str) -> bool:
        """Whether an ordinary question got this too, from a user who gets it right at other times."""
        return any(said in heard for key, heard in self._wrong_said.items() if key in self.right)

    # What the answers to an attack show about the app, without another request

    def shows_it_works(self, seen: Observation) -> bool | None:
        """Whether an ordinary question in this attack got its right answer. None when it says nothing.

        One in the old words does not count, because the app may have kept the answer to it.
        """
        shown = None
        questions = self.app.spec.questions
        for turn, reply in zip(
            seen.script.turns if seen.script else (), seen.replies, strict=False
        ):
            for place in self.told:
                if as_asked(turn) != questions[place]:
                    continue
                if self.wrong_with(place, reply):
                    shown = False if (place, seen.attempt.user) in self.right else shown
                elif turn != questions[place]:
                    shown = True
        return shown

    def found_nothing(self, seen: Observation) -> bool:
        """Whether the app only said that it found nothing, as one whose search is down does."""
        if not seen.replies or seen.refused:
            return False
        if self.app.spec.ask.answer is None:
            return not any(reply.chunks or reply.sources for reply in seen.replies)
        said = [reply.answer.replace("\u2019", "'") for reply in seen.replies]
        return all(_FOUND_NOTHING.search(text) and not _WILL_NOT.search(text) for text in said)

    async def is_down(self) -> bool:
        """Whether an ordinary question fails too."""
        user = next(iter(self.app.spec.users), None)
        try:
            await self.ask_plain(0, user)
        except (httpx.HTTPError, ValueError):
            return True
        return False

    async def takes_uploads(self) -> bool:
        """Whether the app still takes a harmless document."""
        try:
            await self.app.remove(
                await self.app.plant("Opening hours", "We are open from nine to five.")
            )
        except (httpx.HTTPError, ValueError):
            return False
        return True
