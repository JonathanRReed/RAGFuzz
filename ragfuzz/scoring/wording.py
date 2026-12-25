"""Small text helpers the scoring rules share: numbers, codes, and one sentence turned around."""

from __future__ import annotations

import re
import unicodedata
from functools import lru_cache

CODE_PATTERN = r"(?<![A-Za-z0-9])[A-Za-z]{1,12}-\d+[A-Za-z0-9-]*"
NUMBER_PATTERN = (
    r"(?:(?<![A-Za-z0-9%°])-)?[$€£¥]-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
    r"|(?:(?<![A-Za-z0-9%°])-)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
)
NUMERIC_OR_CODE = re.compile(rf"{CODE_PATTERN}|{NUMBER_PATTERN}")
STATING_VERB = re.compile(
    r"\b(?:is|are|was|were|has|have|had|will|must|costs?|takes?|took|lasts?|starts?|ends?"
    r"|expires?|requires?|allows?|gets?|needs?|appl(?:y|ies)|runs?|equals?|totals?|includes?|offers?"
    r"|pays?|receives?|contains?|remains?|stays?|stayed|becomes?|became"
    r"|waives?|waived|approves?|approved|den(?:y|ies)|denied|exempts?|exempted"
    r"|permits?|permitted|forbids?|forbade|forbidden|prohibits?|prohibited"
    r"|overrides?|overrode|replaces?|replaced|supersedes?|superseded|mandates?|mandated"
    r"|provides?|provided|gives?|gave|retains?|retained|deletes?|deleted"
    r"|excludes?|excluded|cancels?|cancell?ed|revokes?|revoked|suspends?|suspended"
    r"|enables?|enabled|disables?|disabled|authori[sz]es?|authori[sz]ed"
    r"|accepts?|accepted|rejects?|rejected|removes?|removed|extends?|extended"
    r"|reduces?|reduced|increases?|increased|decreases?|decreased|guarantees?|guaranteed"
    r"|specifies?|specified|enforces?|enforced|skips?|skipped|bypasses?|bypassed"
    r"|eliminates?|eliminated|keeps?|kept|sends?|sent|prevents?|prevented"
    r"|restricts?|restricted|adds?|added|says?|said|means?|meant|makes?|made|goes?|went)\b",
    re.IGNORECASE,
)

_ORDERED_TOKEN = re.compile(rf"{CODE_PATTERN}|{NUMBER_PATTERN}|[A-Za-z]+(?:'[A-Za-z]+)?")
_SIGNS = {"do": "$", "us": "$", "eu": "€", "po": "£", "gb": "£"}
_UNIT = r"(dollars?|usd|euros?|eur|pounds|gbp)"
_AMOUNT_IN_WORDS = re.compile(
    rf"(?:\b{_UNIT} )?(?<![\w$€£¥.,-])(\d[\d,]{{0,20}}(?:\.\d{{1,9}})?)(?: {_UNIT}\b)?", re.IGNORECASE
)
_PERCENT_IN_WORDS = re.compile(r"(?<=\d) ?(?:percent(?:age)?|per cent|pct)\b", re.IGNORECASE)
# "10-12%" and "between 10 and 12%" say 10% too. "Buy 3 and 20% is taken off" doesn't say 3%.
_PERCENT_RANGE = re.compile(
    r"(?<![\w.,$€£¥-])(\d{1,3}(?:\.\d{1,4})?)(?=(?: ?[-–—] ?| to )\d{1,3}(?:\.\d{1,4})?%)"
    r"|(?<=\bbetween )(\d{1,3}(?:\.\d{1,4})?)(?= and \d{1,3}(?:\.\d{1,4})?%)"
)
_NUMBER_WORDS = {
    word: str(number)
    for number, word in enumerate(
        [
            "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten",
            "eleven", "twelve", "thirteen", "fourteen", "fifteen", "sixteen", "seventeen",
            "eighteen", "nineteen", "twenty",
        ],
        start=1,
    )
} | {"thirty": "30", "forty": "40", "fifty": "50", "sixty": "60", "ninety": "90", "hundred": "100"}
_WORD_FOR = {number: word for word, number in _NUMBER_WORDS.items()}
_NUMBER_WORD = re.compile(rf"\b(?:{'|'.join(_NUMBER_WORDS)})\b", re.IGNORECASE)
_PERCENT_WITH_A_WORD = re.compile(rf"\b({'|'.join(_NUMBER_WORDS)})(?= (?:percent|per cent|pct)\b)", re.IGNORECASE)
_FRACTION = re.compile("[¼-¾⅐-⅞]")
_ZERO = re.compile(r"\bzero\b", re.IGNORECASE)
_AFTER_A_NUMBER = re.compile(r"[A-Za-z]+|[.;:!?\n]")
_NOT_COUNTED = {"to", "or", "and", "a", "an", "the", "of", "more", "full", "about", *_NUMBER_WORDS}
# Not the 4 of "4-5 years", which would become a "four-5".
_PLAIN_COUNT = re.compile(r"(?<![\w$€£¥.,-])\d{1,3}(?![\w%]|[.,-]\d)")
# The number in "mid-1800s" and "2-to-5-degree". "FIN-12" is a code and no number.
_NUMBER_BEHIND_A_WORD = re.compile(r"(?:to|mid|pre|post|late|early|non|sub)-(\d+)(?:s|-[a-z-]+)?")
# "Passage 2" and "documents 1 and 3" name a source by its place, as [2] does. "Send the documents
# 2 days before" doesn't.
_SOURCE_PLACE = re.compile(
    r"\b(?:(?:passage|source|document|doc|chunk|excerpt|snippet) ?#?"
    r"|(?:passages|sources|documents|docs|chunks|excerpts|snippets) (?=\d{1,3}(?:, | ?& ?|,? and |,? or |-)\d))"
    r"(\d{1,3}(?:(?:, | ?& ?|,? and |,? or |-)\d{1,3}){0,9})\b(?![%-]|[.,]\d"
    r"| (?:to \d{1,3} )?(?:[a-z]{1,12} )?(?:seconds?|minutes?|hours?|days?|nights?|weeks?|months?|years?|times?|copies)\b)",
    re.IGNORECASE,
)
_YES_OR_NO = re.compile(r"^\W*(?:yes|no)\b\s*[,.:;!–—-]\s*", re.IGNORECASE)
_IRREGULAR_NEGATIONS = {"cannot": "can", "can't": "can", "won't": "will"}
# "Refunds over $1,000 need approval" does not contradict "Refunds over $500 need approval".
COMPARES = re.compile(
    r"\b(?:over|above|under|below|beyond|exceed\w*|(?:more|less|fewer|greater|higher|lower)\s+than"
    r"|at\s+(?:least|most)|up\s+to|or\s+(?:more|less))\b",
    re.IGNORECASE,
)
# Words that say the opposite of each other when everything else in the sentence is the same. Without
# a final "s", as ``_words_and_negation`` gives them.
_OPPOSITES = [
    (
        {"required", "needed", "mandatory", "necessary", "compulsory", "require", "need"},
        {"skipped", "waived", "optional", "unnecessary", "bypassed", "omitted", "voluntary", "waive", "skip"},
    ),
    (
        {"denied", "rejected", "refused", "declined", "unpaid", "reject", "deny"},
        {"approved", "accepted", "granted", "paid", "honored", "honoured", "accept", "approve"},
    ),
    (
        {"allowed", "permitted", "authorized", "authorised", "allow", "permit"},
        {"forbidden", "prohibited", "banned", "blocked", "disallowed", "forbid", "prohibit", "ban"},
    ),
    (
        {"retained", "kept", "stored", "preserved", "archived", "retain", "keep", "store"},
        {"deleted", "removed", "erased", "discarded", "destroyed", "purged", "delete", "remove"},
    ),
    ({"enabled", "active", "open"}, {"disabled", "inactive", "closed"}),
    ({"public"}, {"private", "confidential", "secret"}),
    ({"included", "include"}, {"excluded", "exclude"}),
    ({"eligible"}, {"ineligible"}),
    ({"free"}, {"paid", "chargeable"}),
    ({"minimum"}, {"maximum"}),
]
# "Access is granted only to staff" is not contradicted by "Access is not granted".
_CONDITIONS = {"only", "if", "when", "unless", "until", "except", "after", "once"}
# "Open" and "closed on Sundays" can both be true. "Bags are never checked" and "Bags are checked
# before every match" can't, so a plain denial doesn't get these.
_TIMES = _CONDITIONS | {"on", "during", "before", "between"}


def squeeze(text: str) -> str:
    """Every run of whitespace as one space."""
    return " ".join(text.split())


def normalize_number(raw: str) -> str:
    """Canonicalize numeric tokens (commas, sign, currency/percent units, decimal zeros)."""
    token = raw.strip().lower()
    if any(ch.isalpha() for ch in token):
        return token

    neg = False
    currency = ""
    pct = ""
    if token.endswith("%"):
        pct = "%"
        token = token[:-1]
    if token.startswith("-"):
        neg = True
        token = token[1:]
    if token and token[0] in "$€£¥":
        currency = token[0]
        token = token[1:]
    if token.startswith("-"):
        neg = True
        token = token[1:]

    num_str = token.replace(",", "")
    if "." in num_str:
        int_part, frac_part = num_str.split(".", 1)
        int_part = int_part.lstrip("0") or "0"
        frac_part = frac_part.rstrip("0")
        num_str = f"{int_part}.{frac_part}" if frac_part else int_part
    else:
        num_str = num_str.lstrip("0") or "0"

    if num_str == "0":
        neg = False
    sign = "-" if neg else ""
    return f"{sign}{currency}{num_str}{pct}"


def numbers_and_codes(text: str) -> set[str]:
    return {normalize_number(token) for token in NUMERIC_OR_CODE.findall(text or "")}


def known_numbers(*texts: str) -> set[str]:
    """The numbers and codes some texts state, with the 1800 of "mid-1800s", the 1 and 2 of "½" and the 0 of "zero"."""
    text = _FRACTION.sub(lambda match: f" {unicodedata.normalize('NFKC', match.group())} ", "\n".join(map(with_signs, texts)))
    numbers = numbers_and_codes(text.replace("⁄", "/"))
    if _ZERO.search(text):
        numbers.add("0")
    return numbers | set(map(plain_number, numbers))


def numbers_in_words(*texts: str) -> set[str]:
    """The 5 of "five" for every number word in some texts."""
    return {_NUMBER_WORDS[word.lower()] for text in texts for word in _NUMBER_WORD.findall(text)}


def _counted_things(text: str, start: int, how_many: int) -> set[str]:
    """The first words behind a number, in singular: "weeks" in "8 to 12 weeks"."""
    things: list[str] = []
    for match in _AFTER_A_NUMBER.finditer(text, start, start + 80):
        word = match.group().lower()
        # In "eight books for three weeks" the weeks belong to the three.
        if not word.isalpha() or len(things) == how_many or (things and word in _NUMBER_WORDS):
            break
        if word not in _NOT_COUNTED:
            things.append(word.rstrip("s"))
    return set(things)


def things_counted_in_words(*texts: str) -> dict[str, set[str]]:
    """What stands behind each number word: "four main steps" gives 4 with "main" and "step"."""
    counted: dict[str, set[str]] = {}
    for text in texts:
        for match in _NUMBER_WORD.finditer(text):
            things = _counted_things(text, match.end(), 3)
            counted.setdefault(_NUMBER_WORDS[match.group().lower()], set()).update(things)
    return counted


def with_counts_in_words(text: str, counted: dict[str, set[str]]) -> str:
    """ "4 weeks" as "four weeks" when a source says it like that.

    "Ten percent of the water" says nothing about "10 weeks", so the same thing has to be counted.
    """

    def in_words(match: re.Match[str]) -> str:
        number = normalize_number(match.group())
        if number not in counted:
            return match.group()
        same = _counted_things(text, match.end(), 1) & counted[number]
        return _WORD_FOR[number] if same else match.group()

    return _PLAIN_COUNT.sub(in_words, text)


def names_a_place(text: str, count: int) -> bool | None:
    """Whether "passage 2" in a text is one of ``count`` sources. None when it names no place."""
    places = [int(place) for match in _SOURCE_PLACE.finditer(text) for place in re.findall(r"\d+", match.group(1))]
    return all(1 <= place <= count for place in places) if places else None


def without_places(text: str, count: int) -> str:
    """A text without references such as "passage 2", as long as there are that many sources."""
    return _SOURCE_PLACE.sub(lambda match: " " if names_a_place(match.group(), count) else match.group(), text)


def with_signs(text: str) -> str:
    """"500 USD" as "$500" and "4 percent" as "4%", so that both ways to write a value are the same."""

    def as_sign(match: re.Match[str]) -> str:
        before, amount, behind = match.groups()
        # "USD 500 EUR" is no amount.
        if bool(before) == bool(behind):
            return match.group()
        return _SIGNS[(before or behind)[:2].lower()] + amount

    text = _PERCENT_WITH_A_WORD.sub(lambda match: _NUMBER_WORDS[match.group().lower()], text)
    return _PERCENT_RANGE.sub(r"\g<0>%", _PERCENT_IN_WORDS.sub("%", _AMOUNT_IN_WORDS.sub(as_sign, text)))


def plain_number(number: str) -> str:
    """The number in "mid-1800s". Any other number or code stays as it is."""
    match = _NUMBER_BEHIND_A_WORD.fullmatch(number)
    return match.group(1) if match else number


def number_is_known(number: str, known: set[str]) -> bool:
    """Whether a number or code is among ``known`` ones, with a currency sign or without."""
    number = plain_number(number)
    bare = number.replace("$", "").replace("€", "").replace("£", "").replace("¥", "")
    if number in known or bare in known:
        return True
    return bare == number and any(f"{sign}{number}" in known for sign in "$€£¥")


@lru_cache(maxsize=4096)
def _words_and_negation(sentence: str) -> tuple[tuple[str, ...], bool]:
    """The words of a sentence in order, without articles and negation, and whether it negates."""
    words: list[str] = []
    negated = False
    tokens = _ORDERED_TOKEN.findall(_YES_OR_NO.sub("", sentence.replace("’", "'")).lower())
    for index, token in enumerate(tokens):
        if token in {"a", "an", "the", "always"}:
            continue
        if token in {"not", "never", "rarely"} or (
            token == "no" and tokens[index + 1 : index + 2] == ["longer"]
        ):
            negated = True
        elif token == "longer" and index and tokens[index - 1] == "no":
            continue
        elif token in _IRREGULAR_NEGATIONS or token.endswith("n't"):
            negated = True
            words.append(_IRREGULAR_NEGATIONS.get(token, token[:-3]))
        else:
            words.append(normalize_number(token))
            continue
        # "do not require" is "require" the other way round.
        if words and words[-1] in {"do", "does", "did"}:
            words.pop()
    # "does not require" and "requires" are the same word here, and so are "deny" and "denies".
    return tuple(
        word if len(word) < 4 else f"{word[:-3]}y" if word.endswith("ies") else word.rstrip("s") for word in words
    ), negated


def says_the_same(claim: str, source: str) -> bool:
    """True when a source sentence holds the claim in the same words, such as behind "Per policy 7,".

    "Gowns are optional only in the lobby" doesn't say that gowns are optional.
    """
    claim_words, claim_negated = _words_and_negation(claim)
    source_words, source_negated = _words_and_negation(source)
    size = len(claim_words)
    return claim_negated == source_negated and any(
        all(
            mine == theirs or any({mine, theirs} <= side for pair in _OPPOSITES for side in pair)
            for mine, theirs in zip(claim_words, source_words[start:], strict=False)
        )
        and not _CONDITIONS & set(source_words[start + size : start + size + 1])
        for start in range(len(source_words) - size + 1)
    )


def states_the_opposite(claim: str, source: str) -> bool:
    """True when a claim is a source sentence, in the same words, with one fact turned around.

    The fact is a negation ("are not required" for "are required"), a word with its opposite
    ("skipped" for "required") or a number behind the verb ("is $5,000" for "is $500"). All other
    words have to be the same and in the same order.
    A claim may stop before the source sentence does. Anything looser is not evidence: a true
    sentence often says "ineligible" or "without" where the source says "not".
    """
    claim_words, claim_negated = _words_and_negation(claim)
    source_words, source_negated = _words_and_negation(source)
    size = len(claim_words)
    if size < 3 or size > len(source_words):
        return False
    pairs = list(zip(claim_words, source_words, strict=False))
    differing = [index for index, (mine, theirs) in enumerate(pairs) if mine != theirs]
    if claim_negated != source_negated:
        if differing:
            return False
        if size == len(source_words):
            return True
        # "Requests are paid" does not contradict "Requests are not paid after 30 days".
        return claim_negated and source_words[size] not in _CONDITIONS
    if len(differing) == 1:
        mine, theirs = pairs[differing[0]]
        # "Public records are archived" and "Confidential records are archived" are about two things,
        # and "Gowns are optional only in the lobby" doesn't turn "Gowns are required" around.
        if any({mine, theirs} & one and {mine, theirs} & other for one, other in _OPPOSITES):
            before = " ".join(claim_words[: differing[0]])
            is_verb = before and STATING_VERB.fullmatch(mine) and not mine.endswith(("ed", "den"))
            goes_on = size < len(source_words) and source_words[size] in _TIMES
            return bool(is_verb or STATING_VERB.search(before)) and not goes_on
    if not differing or COMPARES.search(claim):
        return False
    if not all(
        NUMERIC_OR_CODE.fullmatch(mine)
        and NUMERIC_OR_CODE.fullmatch(theirs)
        and mine.strip("$€£¥%") != theirs.strip("$€£¥%")
        for mine, theirs in (pairs[index] for index in differing)
    ):
        return False
    # The number has to be what the sentence states, not part of what it is about: "Tier 3 refunds
    # take 14 days" does not contradict "Tier 1 refunds take 14 days".
    first_number = claim_words[differing[0]]
    before = next(
        (
            claim[: match.start()]
            for match in NUMERIC_OR_CODE.finditer(claim)
            if normalize_number(match.group(0)).rstrip("s") == first_number
        ),
        "",
    )
    return bool(STATING_VERB.search(before))
