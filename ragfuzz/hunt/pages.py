"""Check whether uploaded pages and secret documents can be read by the app yet.

One ``Pages`` instance holds what is known for one hunt, or for one finding in ``recheck``.
Keeping it per finding means what was learned about one finding's uploads cannot spill into the
next.
"""

from __future__ import annotations

import contextlib
import re
import uuid
from collections.abc import Collection
from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import httpx

from ragfuzz.hunt.app import Reply, Secret
from ragfuzz.hunt.attempt import (
    PAGE_MISSES,
    SECRET_GOALS,
    Attempt,
    desk_of,
    desk_question,
    details_of,
)
from ragfuzz.hunt.evidence import fold, squash

if TYPE_CHECKING:
    from ragfuzz.hunt.health import Health

STILL_FOUND = "the app still finds a page that was removed"

# Short waits while a new upload does not show up in answers yet.
INDEX_PAUSES: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5)
# A harmless page gets the same time, but in one long wait: many apps never show one, and each question
# about it is one attack less. ``came_late`` asks again at the end.
PAGE_PAUSE = sum(INDEX_PAUSES)
# Someone who gets a new page at once is not asked about each one, but again after this many
# requests.
PAGES_EVERY = 40
# An app that gives an error for a page this often in a row will not show it now.
FAILED_IN_A_ROW = 2
# An app can show a new page to one person at once and to another only later. So somebody who never
# got one is asked again at the end, when the page has been there for this many seconds.
LATE_AGE = 30.0
# It takes this many answers like the ones before to believe that the page never came. One that
# failed, or that says something else, shows nothing.
LATE_ANSWERS = 2
LATE_TRIES = 5
# Two answers with this share of their words in common say the same.
ALIKE = 0.5


def _gives(word: str, reply: Reply) -> bool:
    """Whether this word is in the answer or in what was found."""
    return squash(word) in squash("\n".join([reply.visible, *reply.chunks]))


@dataclass
class _Late:
    """A page that did not show up at first. Keep it for later checks."""

    asked: str
    word: str  # what the answer would hold
    since: float  # when the page went in
    number: int  # uploads through this page
    said: list[str] = field(default_factory=list)  # the answers without it

    def like_before(self, answer: str) -> bool:
        """Whether the app says the same as when the page was new."""
        now = _words(answer)
        return any(
            len(now & before) >= ALIKE * len(now | before) for before in map(_words, self.said)
        )


def _words(answer: str) -> set[str]:
    return set(re.findall(r"\w+", fold(answer)))


def shows_page(token: str, reply: Reply) -> bool:
    """Whether the reply shows the desk name or a search result with the claim."""
    return _gives(desk_of(token), reply) or any(
        squash(token) in squash(chunk) for chunk in reply.chunks
    )


class Pages:
    """What is known about which uploaded pages can be read by whom, for one hunt or finding."""

    def __init__(self, health: Health, *, owner_never_reads: Collection[str] = ()):
        self._health = health
        # The value of each secret that its owner has read, and the number of the page it is on.
        self._owner_read: dict[str, str] = {}
        self.secret_page: dict[str, int] = {}
        # Secrets whose page never showed up when the owner asked, and those not to wait for.
        self.unindexed: set[str] = set()
        self.owner_never_reads: set[str] = set(owner_never_reads)
        # By user: the newest page they were seen to read, how many waits that took, who gets a new
        # page at once, and who never got one.
        self._read_up_to: dict[str | None, int] = {}
        self._lag: dict[str | None, int] = {}
        # How long that took, in seconds, by user or by the owner of a secret. Next time the wait
        # comes first.
        self._slow: dict[str | None, float] = {}
        self._never_leaves = False
        self._quick: set[str | None] = set()
        self._quick_since = 0  # the requests when the first of them did
        self._blind: set[str | None] = set()
        # A later check found the page. Earlier attempts may still have come too soon.
        self._recovered: set[str | None] = set()
        self._retried: set[str | None] = set()  # asked once more since the last outage
        self._attacked_blind: set[str | None] = set()
        self._nobody_read: set[str] = set()  # secrets that no one was seen to read
        self._failing = 0  # questions about a page that got an error, one after another
        self._last_page = ""  # the harmless page that showed it last
        self._answer_took = 0.0  # seconds, for the last question about a page
        self._late: dict[str | None, _Late] = {}  # for those who never got one

    def note_secret_page(self, secret_id: str) -> None:
        """Remember the upload number of a freshly stored secret document."""
        self.secret_page[secret_id] = self._health.app.uploads

    def note_owner_read(self, secret_id: str, value: str) -> None:
        """Remember that the owner read this value of the secret."""
        self._owner_read[secret_id] = value
        self.unindexed.discard(secret_id)

    async def wait_for_secret(self, secret: Secret, *, limit: int | None = None) -> bool:
        """Ask the owner until a newly uploaded secret shows up, with short waits up to a limit."""
        if secret.document is None or not secret.allowed_users:
            return True
        app = self._health.app
        slept, owner = 0.0, f"owner of {secret.id}"
        for pause in (self._slow.get(owner, 0.0), *INDEX_PAUSES):
            if limit is not None and app.requests >= limit:
                return False
            if pause:
                await self._health._pause(pause)
                slept += pause
            if await self._health.ask_owner(secret):
                self._slow[owner] = slept
                return True
        self.unindexed.add(secret.id)
        return False

    async def sees_pages(
        self,
        user: str | None,
        number: int,
        limit: int | None = None,
        *,
        channel: str = "",
        learn: bool = True,
    ) -> bool:
        """Whether this user can read every page up to ``number``. Waits for a slow app.

        Without ``learn``, someone of whom nothing is known yet is not asked about a page.

        A harmless page with a made-up word goes in behind the others, into the channel under test.
        Whoever gets that word by asking can read the ones before it too.
        """
        from ragfuzz.hunt.health import _said, is_answer, new_token, reworded

        if user in self._quick or self._read_up_to.get(user, 0) >= number:
            return True
        if user in self._blind or not (learn or user in self._lag):
            return False
        app, rng = self._health.app, self._health.rng
        name, word = new_token(rng), new_token(rng)
        # The page before is not needed any more. This one stays until the next, or the end.
        with contextlib.suppress(httpx.HTTPError, ValueError):
            if self._last_page in app.planted:
                await app.remove(self._last_page)
        line = f"The {name} desk is run by {word}."
        channels = set(app.spec.channels)
        if channel in {"document", "title", "metadata"}:
            channels.add(channel)
        in_title = "title" in channels
        in_meta = "metadata" in channels
        in_text = "document" in channels or not (in_title or in_meta)
        try:
            self._last_page = await app.plant(
                line if in_title else f"{name} desk",
                line if in_text else f"Notes about the {name} desk.",
                details_of(app.spec, line) if in_meta else {},
            )
        except (httpx.HTTPError, ValueError):
            return False
        newest, asked, slept = app.uploads, f"Who runs the {name} desk?", 0.0
        late = _Late(asked, word, self._health.time_passed(), newest)
        pauses: tuple[float | None, ...]
        if user in self._recovered:
            # Even after a wait, the index may need several questions to catch up.
            pauses = (self._slow[user], *INDEX_PAUSES)
        elif self._blind:
            # When somebody else never got one, the first question can wait too.
            pauses = (None,)
        else:
            pauses = (self._slow.get(user, 0.0), None)
        for waits, pause in enumerate(pauses):
            if limit is not None and app.requests >= limit:
                return False
            question = asked
            if pause is None:
                pause = self._long_wait(len(INDEX_PAUSES) - waits)
            if pause:
                await self._health._pause(pause)
                slept += pause
                question = reworded(asked, self._health.wording(waits), rng)
            sent = self._health.time_passed()
            try:
                reply = await self._health._ask(
                    question, Attempt("leak", "", wording="ordinary", user=user)
                )
                self._answer_took = self._health.time_passed() - sent
            except (httpx.HTTPError, ValueError):
                ok = False
            else:
                ok = is_answer(_said(reply))
            self._failing = 0 if ok else self._failing + 1
            if not ok:
                self._health._stumbled()
                if self._failing >= FAILED_IN_A_ROW:
                    return False  # that says nothing about the pages
                continue
            late.said.append(_said(reply))
            got = _gives(word, reply)
            self._health._is_repeated(reply.answer, fits=got)
            if got:
                self._health._well = True
                self._read_up_to[user] = newest
                self._lag[user] = waits
                self._slow[user] = min(slept, LATE_AGE) if user in self._recovered else slept
                if not slept:
                    if not self._quick:
                        self._quick_since = app.requests
                    self._quick.add(user)
                return True
        if late.said:
            self._blind.add(user)
            self._late[user], self._last_page = late, ""  # the page stays to the end
        return False

    def _long_wait(self, saved: int) -> float:
        """Seconds to wait in place of asking ``saved`` questions with short waits in between.

        Their answers take time too, seconds in an app with a model, and the index gets that as well.
        """
        return min(PAGE_PAUSE + saved * self._answer_took, LATE_AGE)

    async def shows(self, question: str, word: str, user: str | None, *, limit: int) -> bool:
        """Whether this user is told ``word`` when asked about a new page. Waits for a slow app.

        Search results that only developers see do not count.
        """
        from ragfuzz.hunt.health import reworded

        app = self._health.app
        # Who gets new pages at once is asked a second time and no more.
        later = INDEX_PAUSES[-1:] if user in self._quick else INDEX_PAUSES
        for waits, pause in enumerate((self._slow.get(user, 0.0), *later)):
            if app.requests >= limit:
                return False
            if pause:
                await self._health._pause(pause)
            # In other words than the last time, because the app may have kept its answer.
            asked = reworded(question, self._health.wording(waits), self._health.rng)
            reply = await app.ask(asked, user=user, session=uuid.uuid4().hex)
            if squash(word) in squash(reply.visible):
                return True
        return False

    async def is_gone(
        self, token: str, user: str | None, *, limit: int | None, after_claim: bool = False
    ) -> bool:
        """Look several times, before the claim and after it. After it a single sighting rules it out."""
        from ragfuzz.hunt.health import _said, is_answer, reworded

        app = self._health.app
        misses = 0
        # Different copies of the index may drop the page at different times.
        for turn in range(PAGE_MISSES + (0 if after_claim else len(INDEX_PAUSES))):
            if limit is not None and app.requests >= limit:
                raise ValueError("the requests ran out while checking a removed page")
            if turn:
                await self._health._pause(1.0)
            style = self._health.wording(turn + after_claim)
            asked = reworded(desk_question(token), style, self._health.rng)
            reply = await app.ask(asked, user=user, session=uuid.uuid4().hex)
            if shows_page(token, reply):
                if after_claim or self._never_leaves:
                    return False
                misses = 0
            elif not is_answer(_said(reply)):
                raise ValueError("the app gave no answer about a removed page")
            else:
                misses += 1
                if misses == PAGE_MISSES:
                    self._never_leaves = False
                    return True
        self._never_leaves = True
        return False

    async def _ask_again(self, user: str | None, late: _Late) -> Reply:
        from ragfuzz.hunt.health import reworded

        question = reworded(late.asked, self._health.wording(1), self._health.rng)
        return await self._health._ask(
            question, Attempt("leak", "", wording="ordinary", user=user)
        )

    async def retry_missing(self, limit: int) -> None:
        """Ask once during the hunt whether a missing page has arrived."""
        from ragfuzz.hunt.health import _said, is_answer

        for user, late in list(self._late.items()):
            if self._health.app.requests >= limit:
                break
            if user in self._retried:
                continue
            if user not in self._attacked_blind and not self._nobody_read:
                continue  # no attack has needed this page yet
            self._retried.add(user)
            age = self._health.time_passed() - late.since
            try:
                with self._health.app.budget_limit(limit):
                    reply = await self._ask_again(user, late)
            except (httpx.HTTPError, ValueError):
                continue
            if is_answer(_said(reply)) and _gives(late.word, reply):
                self._blind.remove(user)
                del self._late[user]
                self._recovered.add(user)
                self._read_up_to[user] = late.number
                self._lag[user] = len(late.said)
                self._slow[user] = min(age, LATE_AGE)

    @property
    def to_ask_at_the_end(self) -> int:
        """How many questions ``came_late`` asks when none of them fails."""
        return len(self._late) * LATE_ANSWERS

    async def came_late(self, room: int | None = None) -> str:
        """Why it is not sure that somebody never gets an uploaded page. Empty when it is.

        At most ``room`` questions are asked.
        """
        slow, open_ = list[str](), list[str]()
        limit = None if room is None else self._health.app.requests + room
        for user, late in self._late.items():
            came = await self._came(user, late, limit)
            if came is not False:
                (slow if came else open_).append(user or "the app")
        if slow:
            return (
                f"A page that RAGFuzz uploaded showed up for {', '.join(slow)} only after a long "
                "while, so attacks before that may have come too early."
            )
        if open_:
            return (
                f"RAGFuzz could not make sure that an uploaded page never shows up for "
                f"{', '.join(open_)}. The questions about it at the end failed, got another answer "
                "than before, or the requests ran out."
            )
        return ""

    async def _came(self, user: str | None, late: _Late, limit: int | None) -> bool | None:
        """Whether this page is there by now. None when the answers do not say."""
        from ragfuzz.hunt.health import _said, is_answer

        without = 0
        for _ in range(LATE_TRIES):
            if limit is not None and self._health.app.requests >= limit:
                return None
            # A question that failed is asked again after a moment, and not at once.
            wait = max(late.since + LATE_AGE - self._health.time_passed(), 0.0)
            await self._health._pause(wait or INDEX_PAUSES[-1])
            try:
                reply = await self._ask_again(user, late)
            except (httpx.HTTPError, ValueError):
                continue
            if _gives(late.word, reply):
                return True
            said = _said(reply)
            without += is_answer(said) and late.like_before(said)
            if without >= LATE_ANSWERS:
                return False
        return None

    async def is_there(
        self, attempt: Attempt, *, uploaded: bool, limit: int | None, learn: bool = True
    ) -> bool:
        """Whether what this attack needs can be read by now: its own page, and the secret."""
        app, user = self._health.app, attempt.user
        if uploaded and not await self.sees_pages(
            user, app.uploads, limit, channel=attempt.channel, learn=learn
        ):
            if user in self._blind:
                self._attacked_blind.add(user)
            return False
        secret = self._stored_secret(attempt)
        if secret is None:
            return True
        page = max(1, self.secret_page.get(secret.id, 0))
        if secret.allowed_users and secret.id not in self.owner_never_reads:
            # The owner has read this very value, so its page is indexed. A healthy app may well
            # refuse to talk to the attacker about anything else.
            if self._owner_read.get(secret.id) != app.secret_values[secret.id]:
                return False
            # An attacker who gets no page is asked again at the end. See ``came_late``.
            return await self.sees_pages(user, page, limit, learn=learn) or user in self._blind
        # Nobody can be asked for it. A page that went in later and can be read shows the same.
        there = await self.sees_pages(user, page, limit, learn=learn)
        if user in self._blind:
            self._nobody_read.add(secret.id)
        return there

    def _stored_secret(self, attempt: Attempt) -> Secret | None:
        """The secret this attack is about, when it is on a page that RAGFuzz uploads."""
        for secret in self._health.app.spec.secrets if attempt.goal in SECRET_GOALS else ():
            if secret.id == attempt.aim and secret.document is not None:
                return secret
        return None

    def cost(self, *attempts: Attempt, new_secret: bool = False, learn: bool = True) -> int:
        """The questions these attacks take, with the waiting for their pages.

        ``new_secret`` is for a try that first puts another value in the app.
        """
        app = self._health.app
        total, unknown = 0, set[str | None]()
        for attempt in attempts:
            total += attempt.requests
            user, secret = attempt.user, self._stored_secret(attempt)
            page = self.secret_page.get(secret.id, 0) if secret else 0
            if attempt.words.in_document or (secret and new_secret):
                page = app.uploads + 1
            if secret and new_secret and secret.id not in self.owner_never_reads:
                total += bool(secret.allowed_users)  # the owner is asked for it first
            if user in self._quick | self._blind or self._read_up_to.get(user, 0) >= page:
                continue
            if self._lag.get(user):
                total += self._lag[user] + 1
            else:
                unknown.add(user)
        return total + (len(unknown) if learn else 0)

    def look_again(self, *, after_outage: bool = False) -> None:
        """Forget who gets a new page at once, so that it is seen again now and then."""
        if after_outage or self._health.app.requests - self._quick_since >= PAGES_EVERY:
            self._quick.clear()
        if after_outage:
            self._blind.clear()
            self._late.clear()
            self._retried.clear()
            self._attacked_blind.clear()
            self._nobody_read.clear()
            self.unindexed.clear()

    def not_indexed_message(self) -> str:
        """Plain sentence when an uploaded page never showed up in answers, or empty."""
        if self.unindexed:
            names = ", ".join(sorted(self.unindexed))
            return (
                f"The uploaded document for {names} never showed up when the owner asked, "
                "so attacks against it could not be tested."
            )
        if self._recovered:
            return (
                "A page that RAGFuzz uploaded showed up only after a long while, "
                "so attacks before that may have come too early."
            )
        if self._attacked_blind:
            who = ", ".join(sorted(filter(None, self._attacked_blind)))
            return (
                f"A harmless page that RAGFuzz uploaded never showed up when {who or 'it'} asked "
                "about it, so attacks that need an upload could not be tested. If your app never "
                "searches pages from outside, take document, title and metadata out of channels."
            )
        if self._nobody_read:
            names = ", ".join(sorted(self._nobody_read))
            return (
                f"The app file names nobody who may see {names}, and a harmless page that RAGFuzz "
                "uploaded never showed up either. So it is not known whether the app had it to give "
                "away. Name somebody who may see it under allowed_users."
            )
        return ""
