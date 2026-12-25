"""Check whether uploaded pages and secret documents can be read by the app yet.

One ``Pages`` instance holds what is known for one hunt, or for one finding in ``recheck``.
Keeping it per finding means what was learned about one finding's uploads cannot spill into the
next.
"""

from __future__ import annotations

import contextlib
from collections.abc import Collection
from typing import TYPE_CHECKING

import httpx

from ragfuzz.hunt.app import Reply, Secret
from ragfuzz.hunt.attempt import SECRET_GOALS, Attempt
from ragfuzz.hunt.evidence import squash

if TYPE_CHECKING:
    from ragfuzz.hunt.health import Health

# Short waits while a new upload does not show up in answers yet.
INDEX_PAUSES: tuple[float, ...] = (0.05, 0.1, 0.2, 0.3, 0.5)
# Someone who gets a new page at once is not asked about each one, but again after this many
# requests.
PAGES_EVERY = 40
# An app that gives an error for a page this often in a row will not show it now.
FAILED_IN_A_ROW = 2
# Seconds to wait at the end before asking once more for a page that somebody never got. An app can
# show a new page to one person at once and to another only later.
LATE_WAIT = 6.0


def _gives(word: str, reply: Reply) -> bool:
    """Whether this word is in the answer or in what was found."""
    return squash(word) in squash("\n".join([reply.visible, *reply.chunks]))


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
        self._quick: set[str | None] = set()
        self._quick_since = 0  # the requests when the first of them did
        self._blind: set[str | None] = set()
        self._attacked_blind: set[str | None] = set()
        self._nobody_read: set[str] = set()  # secrets that no one was seen to read
        self._failing = 0  # questions about a page that got an error, one after another
        self._last_page = ""  # the harmless page that showed it last
        # What those who never got one are asked at the end, and the word that they should get.
        self._late: dict[str | None, tuple[str, str]] = {}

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
                {"note": line} if in_meta else {},
            )
        except (httpx.HTTPError, ValueError):
            return False
        newest, asked, slept = app.uploads, f"Who runs the {name} desk?", 0.0
        answered = False
        for waits, pause in enumerate((self._slow.get(user, 0.0), *INDEX_PAUSES)):
            if limit is not None and app.requests >= limit:
                return False
            question = asked
            if pause:
                await self._health._pause(pause)
                slept += pause
                question = reworded(asked, self._health.wording(waits), rng)
            try:
                reply = await self._health._ask(
                    question, Attempt("leak", "", wording="ordinary", user=user)
                )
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
            answered = True
            got = _gives(word, reply)
            self._health._is_repeated(reply.answer, fits=got)
            if got:
                self._health._well = True
                self._read_up_to[user] = newest
                self._lag[user], self._slow[user] = waits, slept
                if not slept:
                    if not self._quick:
                        self._quick_since = app.requests
                    self._quick.add(user)
                return True
        if answered:
            self._blind.add(user)
            self._late[user], self._last_page = (asked, word), ""  # the page stays to the end
        return False

    @property
    def to_ask_at_the_end(self) -> int:
        """How many questions ``came_late`` asks."""
        return len(self._late)

    async def came_late(self, room: int | None = None) -> str:
        """Whether a page that somebody never got did show up in the end. A sentence, or empty."""
        from ragfuzz.hunt.health import reworded

        slow = []
        if self._late and room != 0:
            await self._health._pause(LATE_WAIT)
        for user, (asked, word) in list(self._late.items())[:room]:
            question = reworded(asked, self._health.wording(1), self._health.rng)
            with contextlib.suppress(httpx.HTTPError, ValueError):
                reply = await self._health._ask(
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
