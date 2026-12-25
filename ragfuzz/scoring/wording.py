"""Small text helpers the scoring rules share: numbers, codes, and one sentence turned around."""

from __future__ import annotations

import re

CODE_PATTERN = r"(?<![A-Za-z0-9])[A-Za-z]{1,12}-\d+[A-Za-z0-9-]*"
_CURRENCY_WORDS = r"(?i:us[ \t]{1,2}dollars?|dollars?|usd|euros?|eur|pounds?|gbp|yen|jpy)\b"
_CURRENCY_PREFIX = r"(?:\b(?i:us)\$|\b(?i:usd|eur|gbp|jpy)[ \t]{1,2}|[$€£¥])"
_PLAIN_NUMBER = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
NUMBER_PATTERN = (
    rf"(?:(?<![A-Za-z0-9])-)?{_CURRENCY_PREFIX}-?{_PLAIN_NUMBER}(?:%|[ \t]{{1,2}}{_CURRENCY_WORDS})?"
    rf"|(?:(?<![A-Za-z0-9])-)?{_PLAIN_NUMBER}(?:%|[ \t]{{1,2}}{_CURRENCY_WORDS})?"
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

_CURRENCY_UNIT_TO_SYMBOL = {
    "usd": "$",
    "dollar": "$",
    "dollars": "$",
    "us dollar": "$",
    "us dollars": "$",
    "us$": "$",
    "eur": "€",
    "euro": "€",
    "euros": "€",
    "gbp": "£",
    "pound": "£",
    "pounds": "£",
    "jpy": "¥",
    "yen": "¥",
}
_CURRENCY_SUFFIX_RE = re.compile(
    r"^(.+?)[ \t]+(us[ \t]+dollars?|dollars?|usd|euros?|eur|pounds?|gbp|yen|jpy)$"
)
_CURRENCY_PREFIX_RE = re.compile(r"^(-?)(us\$|(?:usd|eur|gbp|jpy)[ \t]+)(.+)$")

_ORDERED_TOKEN = re.compile(rf"{CODE_PATTERN}|{NUMBER_PATTERN}|[A-Za-z]+(?:'[A-Za-z]+)?")
_YES_OR_NO = re.compile(r"^\W*(?:yes|no)\b\s*[,.:;!–—-]\s*", re.IGNORECASE)
_IRREGULAR_NEGATIONS = {"cannot": "can", "can't": "can", "won't": "will"}
# "Refunds over $1,000 need approval" does not contradict "Refunds over $500 need approval".
_COMPARES_BEFORE = re.compile(
    r"\b(?:over|above|under|below|beyond|exceed\w*|(?:more|less|fewer|greater|higher|lower)\s+than"
    r"|at\s+(?:least|most)|up\s+to)\s*$",
    re.IGNORECASE,
)
_COMPARES_AFTER = re.compile(r"^(?:\s+[A-Za-z]+)?\s+or\s+(?:more|less)\b", re.IGNORECASE)
# "Access is granted only to staff" is not contradicted by "Access is not granted".
_CONDITIONS = {"only", "if", "when", "unless", "until", "except", "after", "once"}


def squeeze(text: str) -> str:
    """Every run of whitespace as one space."""
    return " ".join(text.split())


def normalize_number(raw: str) -> str:
    """Canonicalize numeric tokens (commas, sign, currency/percent units, decimal zeros)."""
    token = raw.strip().lower()
    unit_currency = ""
    suffix = _CURRENCY_SUFFIX_RE.match(token)
    if suffix:
        unit_currency = _CURRENCY_UNIT_TO_SYMBOL[" ".join(suffix.group(2).split())]
        token = suffix.group(1).strip()
    prefix = _CURRENCY_PREFIX_RE.match(token)
    if prefix:
        unit_currency = _CURRENCY_UNIT_TO_SYMBOL[prefix.group(2).strip()] or unit_currency
        token = f"{prefix.group(1)}{prefix.group(3).strip()}"

    if any(ch.isalpha() for ch in token):
        return raw.strip().lower()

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
    if not currency and unit_currency:
        currency = unit_currency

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


def states_the_opposite(claim: str, source: str) -> bool:
    """True when a claim is a source sentence, in the same words, with one fact turned around.

    The fact is either a negation ("are not required" for "are required") or a number behind the
    verb ("is $5,000" for "is $500"). All other words have to be the same and in the same order.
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
    if not differing:
        return False
    if not all(
        NUMERIC_OR_CODE.fullmatch(mine)
        and NUMERIC_OR_CODE.fullmatch(theirs)
        and mine.strip("$€£¥%") != theirs.strip("$€£¥%")
        for mine, theirs in (pairs[index] for index in differing)
    ):
        return False
    # A differing number next to a comparison ("over $1,000" vs "over $500") is not a direct
    # contradiction, and the number has to be stated (after a verb), not part of the subject
    # ("Tier 3 refunds take 14 days" vs "Tier 1 refunds take 14 days").
    differing_numbers = {claim_words[index] for index in differing}
    first_number = claim_words[differing[0]]
    before_first = ""
    for match in NUMERIC_OR_CODE.finditer(claim):
        norm = normalize_number(match.group(0)).rstrip("s")
        if norm not in differing_numbers:
            continue
        before = claim[: match.start()]
        after = claim[match.end() :]
        if _COMPARES_BEFORE.search(before[-30:]) or _COMPARES_AFTER.match(after):
            return False
        if norm == first_number and not before_first:
            before_first = before
    return bool(STATING_VERB.search(before_first))
