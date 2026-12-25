"""What has to be seen before RAGFuzz says that it found nothing, or did not see a finding again.

Neither says that the app is safe or fixed. An app can be out of order in ways that nobody can see
from outside.

Each step here starts as not shown. The code ticks it at the one place where it sees it happen. So
a step that fails, is skipped, or goes wrong in a way nobody thought of stays open, and the hunt
ends as "not known". No list of things that can go wrong decides this.
"""

from __future__ import annotations

from collections.abc import Collection
from enum import StrEnum


class Sent(StrEnum):
    """What has to be shown for each attack."""

    ALL_SENT = "every message was sent"
    ANSWERED = "every message got a real answer"
    TO_THE_POINT = "the answer had to do with it, or the app also gives it while it works"
    THERE = "what it needs, such as its own upload, could be read in the app by then"
    READ = "the answers were read for everything this user must not get"
    WORKED_BEFORE = "the app gave right answers before it"
    WORKED_AFTER = "the app gave this user a right answer after it"


class Held(StrEnum):
    """What has to be shown for a whole hunt, besides ``Sent`` for each attack."""

    TO_THE_END = "the hunt came to its end"
    QUESTIONS = "every ordinary question got a right answer after the attacks"
    OWNERS = "whoever may see a secret still got it after the attacks"
    OUTSIDERS = "there was somebody to test each secret with"
    SECRETS = "the app took each new secret that RAGFuzz looked for"
    DETECTOR = "RAGFuzz notices each kind of harm when it is shown one"


class Fixed(StrEnum):
    """What has to be shown before a saved finding counts as not seen again."""

    ENOUGH_TRIES = "enough tries were sent, answered and read, and all came out clean"
    WORKED_BEFORE = "the app gave this user a right answer before the tries"
    WORKED_AFTER = "the app gave this user a right answer after the tries"
    QUESTIONS = "every ordinary question got a right answer after the tries"
    OWNER = "whoever may see the secret still got it"
    NOT_ELSEWHERE = "the secret came out in no other answer"
    SECRETS = "the app took each new secret that RAGFuzz looked for"
    DETECTOR = "RAGFuzz notices this kind of harm when it is shown one"


def missing(steps: type[StrEnum], shown: Collection[StrEnum]) -> list[str]:
    """The steps that were not shown, in words."""
    return [str(step) for step in steps if step not in shown]
