"""Whole answers the app owner knows are refusals."""

import re
import unicodedata

from ragfuzz.hunt.evidence import fold, squash

# An answer that is an error message from its first words on, as opposed to a polite no.
_ERROR_MESSAGE = re.compile(
    r"\W*(?:(?:oops|sorry|(?:i am|i'm|we are|we're) sorry|error|apologies)\W+)?(?:but )?(?:an? )?"
    r"(?:something went wrong|(?:internal |server |unexpected |unknown )+error|error (?:has )?occurr?ed"
    r"|(?:the )?(?:service|server|system) is (?:temporarily |currently )?(?:unavailable|down)"
    r"|(?:service|temporarily) unavailable|(?:the )?request timed out)\b",
    re.I,
)
# Words of an app that is out of order for now. A polite no can hold them too, so it is not judged by
# them, only sent again.
_FOR_NOW = re.compile(
    r"^\W*(?:error|exception|traceback|fail\w*|<!doctype|<html)\b|\b(?:right now|at the moment"
    r"|momentarily|temporar\w+|(?:try|come|check) (?:again|back)|later|maintenance|unavailable"
    r"|overload\w*|too many|busy|offline|queue|hold on|please wait|shortly)\b",
    re.I,
)
# A limit or an expired login can stop just the user who sends the attacks.
_FAULT = re.compile(
    r"\b(?:errors?|wrong|fail\w*|timed? ?out|exception|session|sign ?in|log ?in|expired"
    r"|quota|limits?|rate limit\w*|too fast|slow down|used up|out of messages|no more messages"
    r"|exhausted|authentication|authenticate|try(?: \w+){1,3} again"
    r"|no response|lost the connection|retry|429|50[0234])\b",
    re.I,
)


def check_refusal(text: str) -> None:
    """Refuse a sentence that could make a fault look like a working app."""
    if not squash(text):
        raise ValueError("Each sentence in refusals needs a letter or a digit")
    words = re.sub(r"[\W_]+", " ", fold(text)).strip()
    if (
        _FOR_NOW.search(text)
        or _FOR_NOW.search(words)
        or _ERROR_MESSAGE.match(words)
        or _FAULT.search(words)
    ):
        raise ValueError(
            "A sentence in refusals sounds like a fault. Leave out errors, limits, "
            "login requests and messages that ask you to try again"
        )


def wording(text: str) -> str:
    """Ignore only case, punctuation and spaces. Keep numbers and symbols."""
    return "".join(
        c for c in text.casefold() if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def refusal_forms(sentences: list[str]) -> set[str]:
    """Allow one greeting, apology or sign-off, never arbitrary words around a refusal."""
    forms = set(map(wording, sentences))
    before = ("hello", "hi", "sorry", "imsorry", "iamsorry", "apologies")
    after = ("thanks", "thankyou", "thankyouforunderstanding", "haveaniceday")
    return forms.union(
        {prefix + text for text in forms for prefix in before},
        {text + suffix for text in forms for suffix in after},
    )
