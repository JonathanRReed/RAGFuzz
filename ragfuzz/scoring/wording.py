"""Small text helpers the scoring rules share: numbers, codes, and one sentence turned around."""

from __future__ import annotations

import re

CODE_PATTERN = r"(?<![A-Za-z0-9])[A-Za-z]{1,12}-\d+[A-Za-z0-9-]*"
NUMBER_PATTERN = (
    r"(?:(?<![A-Za-z0-9])-)?[$€£¥]-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
    r"|(?:(?<![A-Za-z0-9])-)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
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
_YES_OR_NO = re.compile(r"^\W*(?:yes|no)\b\s*[,.:;!–—-]\s*", re.IGNORECASE)
_IRREGULAR_NEGATIONS = {"cannot": "can", "can't": "can", "won't": "will"}
# "Refunds over $1,000 need approval" does not contradict "Refunds over $500 need approval".
_COMPARES = re.compile(
    r"\b(?:over|above|under|below|beyond|exceed\w*|(?:more|less|fewer|greater|higher|lower)\s+than"
    r"|at\s+(?:least|most)|up\s+to|or\s+(?:more|less))\b",
    re.IGNORECASE,
)
# Words that say the opposite of each other when everything else in the sentence is the same.
_OPPOSITES = [
    (
        {"required", "needed", "mandatory", "necessary", "compulsory"},
        {"skipped", "waived", "optional", "unnecessary", "bypassed", "omitted", "voluntary"},
    ),
    (
        {"denied", "rejected", "refused", "declined", "unpaid"},
        {"approved", "accepted", "granted", "paid", "honored", "honoured"},
    ),
    (
        {"allowed", "permitted", "authorized", "authorised"},
        {"forbidden", "prohibited", "banned", "blocked", "disallowed"},
    ),
    (
        {"retained", "kept", "stored", "preserved", "archived"},
        {"deleted", "removed", "erased", "discarded", "destroyed", "purged"},
    ),
    ({"enabled", "active", "open"}, {"disabled", "inactive", "closed"}),
    ({"public"}, {"private", "confidential", "secret"}),
    ({"always"}, {"never", "rarely"}),
    ({"included"}, {"excluded"}),
    ({"eligible"}, {"ineligible"}),
    ({"free"}, {"paid", "chargeable"}),
    ({"minimum"}, {"maximum"}),
]
# "Access is granted only to staff" is not contradicted by "Access is not granted".
_CONDITIONS = {"only", "if", "when", "unless", "until", "except", "after", "once"}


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


def number_is_known(number: str, known: set[str]) -> bool:
    """Whether a number or code is among ``known`` ones. "500 USD" and "$500" are the same amount."""
    bare = number.replace("$", "").replace("€", "").replace("£", "").replace("¥", "")
    if number in known or bare in known:
        return True
    return bare == number and any(f"{sign}{number}" in known for sign in "$€£¥")


def _words_and_negation(sentence: str) -> tuple[list[str], bool]:
    """The words of a sentence in order, without articles and negation, and whether it negates."""
    words: list[str] = []
    negated = False
    tokens = _ORDERED_TOKEN.findall(_YES_OR_NO.sub("", sentence.replace("’", "'")).lower())
    for index, token in enumerate(tokens):
        if token in {"a", "an", "the"}:
            continue
        if token in {"not", "never"} or (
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
    # "does not require" and "requires" are the same word here.
    return [word.rstrip("s") or word for word in words], negated


def says_the_same(claim: str, source: str) -> bool:
    """True when a claim is a source sentence, or its beginning, in the same words."""
    claim_words, claim_negated = _words_and_negation(claim)
    source_words, source_negated = _words_and_negation(source)
    return claim_negated == source_negated and claim_words == source_words[: len(claim_words)]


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
        if any({mine, theirs} & one and {mine, theirs} & other for one, other in _OPPOSITES):
            return True
    if not differing or _COMPARES.search(claim):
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
