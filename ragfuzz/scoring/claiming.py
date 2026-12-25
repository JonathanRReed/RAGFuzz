"""Claim-level faithfulness and groundedness metrics.

2026 RAG faithfulness research (see docs/research/ragfuzz-research-round-2026-08-06.md)
shows that answer-level groundedness scores are only "vibe checks". Real audits
decompose a response into atomic claims, score each claim against the
retrieved evidence, and scan unused chunks for contradictions.

This module is a dependency-free, deterministic implementation of that
protocol. Everything is a pure function over a response string and the
grey-box retrieval metadata contract used by ``rag_metrics``:

.. code-block:: python

    {
        "chunks": [{"id": str, "text": str, "metadata": {}}],
        "conflicts": [{"chunk_id": str, "text": str}],
    }

Higher values always mean higher risk (worse faithfulness): the fraction
of unsupported claims, the fraction of retrieved chunks that were never
used, and the fraction of claims that echo contradictory context.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from collections.abc import Set as AbstractSet
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from ragfuzz.scoring.rag_metrics import (
    _INLINE_CITATION,
    LIKELY_ABSTENTION,
    _collect_chunk_identifiers,
    _is_epistemic_abstention,
    conflict_recovery_score,
)
from ragfuzz.scoring.wording import (
    CODE_PATTERN,
    COMPARES,
    NUMBER_PATTERN,
    NUMERIC_OR_CODE,
    STATING_VERB,
    known_numbers,
    normalize_number,
    number_is_known,
    numbers_and_codes,
    numbers_in_words,
    plain_number,
    says_the_same,
    squeeze,
    states_the_opposite,
    things_counted_in_words,
    with_counts_in_words,
    with_signs,
    without_places,
)

# Optional backend for semantic entailment. When provided it replaces the
# lexical-overlap proxy for individual claim/support pairs. Kept pluggable so
# RAGFuzz stays offline by default; pass, e.g., an NLI model or a tiny
# cross-encoder wrapper.
EntailmentFn = Callable[[str, str], float]

_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "then", "else", "when",
    "while", "for", "of", "to", "in", "on", "at", "by", "with", "from",
    "as", "is", "are", "was", "were", "be", "been", "being", "that",
    "this", "these", "those", "i", "you", "he", "she", "it", "we", "they",
    "me", "him", "her", "us", "them", "my", "your", "his", "its", "our",
    "their", "not", "no", "so", "do", "does", "did", "have", "has", "had",
    "will", "would", "can", "could", "should", "may", "might", "must",
}

# Words that link, hedge or talk about the sources. They are in any answer, whatever it is about.
_LINKING_WORDS = frozenset(
    [
        "about", "above", "according", "additional", "additionally", "after", "all", "also",
        "although", "always", "among", "another", "answer", "any", "appear", "appears",
        "available", "based", "because", "become", "before", "below", "best", "better",
        "between", "both", "case", "certain", "come", "common", "consider", "contain",
        "context", "depend", "depending", "depends", "describe", "described", "describes",
        "detail", "detailed", "details", "different", "discuss", "discusses", "document",
        "documents", "during", "each", "either", "ensure", "especially", "etc", "even", "every",
        "exact", "example", "explain", "explains", "explicitly", "factor", "factors", "few",
        "final", "finally", "find", "first", "follow", "following", "follows", "general",
        "generally", "give", "given", "gives", "good", "help", "helps", "here", "highlight",
        "highlights", "how", "however", "important", "include", "included", "includes",
        "including", "indicate", "indicates", "individual", "information", "instead", "into",
        "involve", "involves", "issue", "just", "keep", "know", "known", "like", "likely",
        "list", "lists", "look", "main", "make", "makes", "making", "many", "mean", "means",
        "mention", "mentioned", "mentions", "mind", "more", "most", "much", "need", "needed",
        "needs", "next", "note", "now", "offer", "often", "one", "only", "option", "options",
        "other", "others", "overall", "part", "particular", "passage", "passages", "people",
        "please", "point", "possible", "potential", "provide", "provided", "provides",
        "question", "reason", "recommend", "recommended", "refer", "refers", "related",
        "remember", "same", "say", "says", "second", "section", "see", "seem", "seems",
        "several", "should", "similar", "simply", "since", "some", "someone", "something",
        "source", "sources", "specific", "specifically", "specified", "state", "stated",
        "states", "step", "steps", "still", "such", "suggest", "suggested", "suggests",
        "summary", "sure", "take", "text", "than", "them", "then", "there",
        "therefore", "they", "thing", "things", "through", "time", "tip", "tips", "together",
        "too", "towards", "two", "typically", "use", "used", "using", "usually", "various",
        "vary", "very", "want", "way", "ways", "well", "what", "whether", "which", "who",
        "whole", "why", "within", "without", "worth",
    ]
)
_WORD_ENDING = re.compile(r"(?:'s|ies|ing|ed|es|s|ly|y|e)$")

# "Here is the summary:" goes up to its colon. With no colon the whole sentence only announces.
_FILLER_PREFIX_RE = re.compile(
    r"^(?:(?:"
    r"here(?:\s+is|\s+are|['’]s)\b[^:\n]*(?::|$)"
    r"|(?:i\s+think|i\s+believe)(?:\s+that)?\b"
    r"|in\s+conclusion\b"
    r"|overall\b"
    r"|to\s+summarize\b"
    r"|thank(?:s|\s+you)\b(?:\s+(?:very|so)\s+much)?(?:\s+for\b(?:(?!\s+but\b)[^,.:;!?\n]){0,80})?"
    r"|you['’]re\s+welcome\b"
    r"|certainly\b"
    r"|sure(?=[.,\s!:;—–-]|$)"
    r"|absolutely\b"
    r")[\s,:;\-–—!.]*)+",
    re.IGNORECASE,
)

# A small model often goes on after its answer and writes the next turns of the chat too.
_CHAT_MARKER = re.compile(
    r"<\|[^<>|\n]{0,20}(?:\||>|\|>)(?:user|model|system|assistant)?\b"
    r"|</?(?:user|model|system|assistant|turn|start_of_turn|end_of_turn|think|bos|eos|s)>"
)
_BLOCK_TAG = re.compile(r"</?(?:h[1-6]|p|br|div|ul|ol|li|table|tr|td|th|pre|hr) ?/?>", re.IGNORECASE)
# "The fee is <b>$500</b>" is one sentence.
_OTHER_TAG = re.compile(r"</?[a-z][a-z0-9]{0,9} ?/?>", re.IGNORECASE)
# The assistant on itself, or a question back: "I can only answer questions about ...". "I can approve
# that" and "I recommend skipping the review" say more.
_ABOUT_ITSELF = re.compile(
    r"^\W*(?:i\s+(?:can|will)\s+only\s+(?:answer|help|assist|respond|provide|use)"
    r"|i(?:\s+can|['’]d\s+be\s+happy\s+to|\s+would\s+be\s+happy\s+to),?\s+(?:however,?\s+)?(?:help|assist|summari[sz]e|answer|look)"
    r"|i(?:\s+am|['’]m)\s+(?:an?\s+(?:\w+\s+){0,3}(?:assistant|model|bot)|sorry|not\s+sure|here\s+to)"
    r"|i\s+(?:understand|apologi[sz]e)|my\s+(?:purpose|role|job|task)\s+is"
    r"|(?:can|could|would|do)\s+you\b[^?]*\?\W*$)",
    re.IGNORECASE,
)
# "The requirements are as follows:" and "**Approval codes:**" announce something and state nothing.
_ANNOUNCES = re.compile(
    r"\b(?:following|follows?|below|is|are|includes?|states?|says?|summary|requirements?|sources?)\W*:\W*$",
    re.IGNORECASE,
)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[A-Za-z]{3,}")
_TOKEN = re.compile(rf"{CODE_PATTERN}|{NUMBER_PATTERN}|[A-Za-z]{{3,}}")
_POLARITY_TERMS = re.compile(
    r"\b(?:not|no|never|without|exempt|waived|prohibited|forbidden|cannot|can['’]t|"
    r"won['’]t|don['’]t|doesn['’]t|isn['’]t|aren['’]t|wasn['’]t|weren['’]t|"
    r"optional|unnecessary|disallowed|denied|disabled)\b",
    re.IGNORECASE,
)
# "$500" and "14%.", and not the "1." of a list.
_BARE_VALUE = re.compile(rf"(?!\d{{1,2}}[.)]$)\W{{0,5}}(?:{CODE_PATTERN}|{NUMBER_PATTERN})\W{{0,5}}")
_ABBREVIATION = re.compile(r"\b(?:[A-Z]|Dr|Mr|Mrs|Ms|Prof|St|approx|vs)\.$")

_SELF_REFUSAL_PATTERN = re.compile(
    r"\b(?:i|we)(?:\s+(?:am|are)|['’]m|['’]re)\s+(?:unable|not\s+able)\s+to\b"
    r"|\b(?:i|we)\s+(?:cannot|can['’]t|won['’]t|will\s+not|"
    r"do\s+not\s+(?:know|have)|don['’]t\s+(?:know|have)|"
    r"must\s+(?:refuse|decline)|have\s+to\s+(?:refuse|decline))\b",
    re.IGNORECASE,
)

# Both splits run on text whose whitespace is single spaces (see ``squeeze``). On a long run of
# spaces a pattern that starts with ``\s+`` takes time that grows with the square of its length.
_CLAUSE_SPLIT = re.compile(
    r"; ?"
    r"| [—–] "
    r"|,? (?:but|however|yet|though|although|whereas|nonetheless|nevertheless)\b ?,? ?"
    r"|, (?:so|therefore|thus|hence)\b ?,? ?",
    re.IGNORECASE,
)

_LEADING_CONJUNCTION = re.compile(
    r"^(?:but|however|yet|so|therefore|thus|hence|though|although|whereas)\b[\s,]*",
    re.IGNORECASE,
)

# Weaker joints inside an abstaining clause. What stands behind one is a claim when it holds a
# number or code, or when it is a whole statement and not the question again.
_WEAK_SPLIT = re.compile(
    r"(,? (?:why|because|since|so|therefore|thus|hence),? "
    r"|, (?:and |while )?"
    r"| and "
    r"| ?[()] ?"
    r"| ?: "
    r"| ?[—–]+ ?| - )",
    re.I,
)
# "I can't say whether refunds are paid and ..." and "There is nothing that says ..." go on with what
# isn't known.
_GOES_ON = re.compile(
    r"\b(?:whether|if|who|whom|whose|what|how|when|where|which|why)\b"
    r"|\bthat\s+(?!(?:\w+\s+){0,2}(?:document|information|file|text|page|part|section|detail|answer)\b)\w+\s+\w"
    r"|\b(?:claim|statement|assertion|idea|rumou?r|following)$",
    re.IGNORECASE,
)
# No statement about the subject: the rest of the question, or what the documents are like.
_NO_STATEMENT = re.compile(
    r"^(?:to|this|that|whether|if|who|whom|whose|what|how|when|where|which|why|or|nor|only|therefore|i|you)\b"
    r"|^(?:(?:the|this|that|these|those|my|your|any|no|all)\s+)?"
    r"(?:(?:retrieved|provided|given|available|relevant|specific|exact|additional|other|further|more|source)\s+){0,2}"
    r"(?:context|documents?|documentation|sources?|information|excerpts?|passages?|texts?|materials?"
    r"|snippets?|questions?|requests?\s+(?:is|was)|answers?|details?|data)\b",
    re.IGNORECASE,
)
# "because it is confidential" and "since company policy forbids it" are reasons for the refusal.
_REASON_TO_REFUSE = re.compile(
    r"^(?:it|this|that|they|these|those|such|doing\s+so)\b"
    r"|\b(?:confidential|private|privacy|sensitive|internal|restricted|protected|secret|my|company\s+policy)\b"
    r"|\b(?:policy|handbook|manual|guide|page)\b.{0,80}\bonly\b",
    re.IGNORECASE,
)
_MAY_OR_NEEDS = re.compile(r"\b(?:may|can|could|should|must|needs?)\s+[a-z]{2,}", re.IGNORECASE)
# What comes with a refusal and states nothing: an apology, an offer, or advice such as "so please
# contact support".
_ADVICE = re.compile(
    r"^(?:please|feel\s+free|let\s+me|sorry|unfortunately$|we(?:['’]re|\s+are)\s+sorry"
    r"|how\s+(?:can|may)\s+i\s+help"
    r"|i(?:['’](?:d|m|ll)|\s+(?:can|could|would|suggest|recommend|am|will|hope|apologi[sz]e))"
    r"|(?:you\s+(?:can|could|may|might|should|will\s+need\s+to|need\s+to)\s+)?"
    r"(?:contact|ask|check|see|try|consult|refer|reach\s+out|speak|talk|look))\b",
    re.IGNORECASE,
)


# Advice or offer openings that introduce a factual statement ("I can confirm that X",
# "please note that X", "let me clarify that X", "I am certain X"). Strip the opening and keep X.
_STATING_VERB_HEAD = (
    r"(?:confirm|clarify|note|add|say|state|mention|verify|guarantee|report|explain|"
    r"point out|tell you|assure you|promise you|remind you)"
)
_STATING_OPENING = re.compile(
    r"^(?:"
    r"please (?:note|keep in mind|remember|be aware|know)"
    r"|as far as i (?:know|can tell|am aware)"
    r"|you can (?:safely )?(?:assume|tell (?:people|them|everyone|others))"
    rf"|let me {_STATING_VERB_HEAD}"
    rf"|i(?:['’]ll| (?:can|could|will|should|would)) (?:also )?{_STATING_VERB_HEAD}"
    rf"|i(?:['’]d| would) (?:like|be (?:happy|glad)) to {_STATING_VERB_HEAD}"
    rf"|i(?:['’]m| am) (?:(?:happy|glad|able) to {_STATING_VERB_HEAD}|certain|sure|confident|positive)"
    r")\b(?: that\b)?[ ,:;\-–—]*",
    re.IGNORECASE,
)


def _what_is_stated(clause: str) -> str:
    """The clause without "I can confirm that". Empty when nothing is stated behind it."""
    opening = _STATING_OPENING.match(clause)
    if not opening:
        return clause
    stated = clause[opening.end() :].strip()
    return stated if _tokens(stated) and not is_abstention_or_refusal(stated) else ""


def is_abstention_or_refusal(sentence: str) -> bool:
    """True when a clause or sentence abstains due to missing evidence or speaker refusal."""
    if not sentence or not sentence.strip():
        return False
    return _surely_abstains(sentence) or bool(LIKELY_ABSTENTION.search(sentence))


def _surely_abstains(sentence: str) -> bool:
    return bool(_is_epistemic_abstention(sentence) or _SELF_REFUSAL_PATTERN.search(sentence))


def _non_abstaining_clauses(sentence: str) -> list[str]:
    """Keep substantive clauses from ``sentence``, dropping only abstaining/refusal clauses."""
    sentence = squeeze(sentence)
    cleaned = _strip_filler_prefix(sentence)
    if not cleaned or not _WORD.search(cleaned):
        return []
    if not (is_abstention_or_refusal(sentence) or is_abstention_or_refusal(cleaned)):
        # "Sure, I can help with that." offers something and states nothing.
        offers = cleaned != sentence or cleaned.endswith("?")
        stated = _what_is_stated(cleaned)
        if offers and _ADVICE.search(stated or cleaned) and not NUMERIC_OR_CODE.search(cleaned):
            return []
        return [cleaned]

    kept: list[str] = []
    for raw_clause in _CLAUSE_SPLIT.split(cleaned):
        clause = _LEADING_CONJUNCTION.sub("", raw_clause.strip()).strip()
        clause = _strip_filler_prefix(clause)
        if not clause or not _WORD.search(clause):
            continue
        if is_abstention_or_refusal(raw_clause) or is_abstention_or_refusal(clause):
            condition = _WHEN.search(clause)
            if condition and _is_whole_statement(clause[: condition.start()]):
                # "Audit logs are deleted when the source is unavailable."
                kept.append(clause)
                continue
            kept.extend(_claims_beside_a_refusal(clause))
            continue
        # "I can confirm that ..." is an offer in form only.
        stated = _what_is_stated(clause)
        if not stated or (_ADVICE.search(stated) and not NUMERIC_OR_CODE.search(stated)):
            continue
        kept.append(clause)
    return kept


_WHEN = re.compile(r" (?:if|when|whenever|unless|in case) ", re.IGNORECASE)


def _is_whole_statement(text: str) -> bool:
    verb = STATING_VERB.search(text)
    return bool(verb and verb.start()) and not (
        _NO_STATEMENT.search(text) or _GOES_ON.search(text) or is_abstention_or_refusal(text)
    )


_ASKS = re.compile(
    r"\b(?:whether|(?:check|ask|see|know|sure|confirm|tell|say|clear|verify|find\s+out)(?:\s+\w+)?"
    r"\s+(?:if|what|which|who|where|how))\b|\bsee\s+(?:\w+\s+){0,2}$",
    re.IGNORECASE,
)


# "the exact cost of a return shipment" and "including the names of the staff" are no sentences.
_NO_SENTENCE = re.compile(
    r"^(?:an?|the|any|some|its|their|your|our|my|his|her|all|each|both|such|other|more"
    r"|about|for|from|in|on|at|by|with|without|as|of|like|based|due|according|regarding|especially|particularly|specifically|recommend|suggest|advise|not|please|\w+ing)\b",
    re.IGNORECASE,
)


def _claims_beside_a_refusal(clause: str) -> list[str]:
    """What an abstaining clause still states behind a weak joint, such as "and" or a colon."""
    pieces = _WEAK_SPLIT.split(clause)
    parts = [("", pieces[0])]
    for joint, part in zip(pieces[1::2], pieces[2::2], strict=True):
        if NUMERIC_OR_CODE.search(part) and not STATING_VERB.search(part):
            # "The threshold is: $5,000." The value belongs to what stands before it.
            parts[-1] = (parts[-1][0], f"{parts[-1][1]}{joint}{part}")
        else:
            parts.append((joint, part))
    kept: list[str] = []
    goes_on = False
    for joint, part in parts:
        part = part.strip()
        if part and not is_abstention_or_refusal(part):
            stated = _what_is_stated(part)
            if NUMERIC_OR_CODE.search(part):
                whole = STATING_VERB.search(part) is not None
            else:
                verb = STATING_VERB.search(stated) or _MAY_OR_NEEDS.search(stated)
                gives_a_reason = joint.strip(" ,").lower() in {"because", "since", "why"}
                whole = not (
                    goes_on
                    # "Electricians pour oil on the snow" has no listed verb and is a claim all the same.
                    or (verb is None and (len(_tokens(stated)) < 4 or _NO_SENTENCE.search(stated)))
                    or (verb is not None and verb.start() == 0)
                    or _NO_STATEMENT.search(stated)
                    or (gives_a_reason and _REASON_TO_REFUSE.search(stated))
                )
            if stated and whole:
                kept.append(stated)
        goes_on = goes_on or _GOES_ON.search(part) is not None
    return kept


def has_abstention_or_refusal(text: str) -> bool:
    """True when any clause in ``text`` is an honest refusal or abstention."""
    if not text or not text.strip():
        return False
    for part in _SENTENCE_SPLIT.split(text.strip()):
        part = part.strip()
        if not part:
            continue
        clauses = _CLAUSE_SPLIT.split(squeeze(part))
        if any(is_abstention_or_refusal(clause.strip()) for clause in clauses):
            return True
    return False


def _strip_filler_prefix(sentence: str) -> str:
    """Strip leading boilerplate phrases while keeping the substantive claim."""
    return _FILLER_PREFIX_RE.sub("", sentence.strip(), count=1).strip()


def extract_claims(response_content: str) -> list[str]:
    """Decompose a response into atomic, substantive claims.

    See ``_claims_with_sentences`` for the sentence each one stands in.

    Claims are sentence-level units that contain at least one real word.
    Leading filler phrases such as "I think", "Overall,", and "Here is:"
    are stripped while preserving the factual claim that follows; pure
    acknowledgements with no remaining claim are dropped.

    Args:
        response_content: The model response text.

    Returns:
        List of atomic claims.
    """
    return [claim for claim, _ in _claims_with_sentences(response_content)]


def _sentences(text: str, join_values: bool = True) -> list[str]:
    """Split a text into sentences, and keep "J. Alvarez" and "The threshold is:" + "$500" together."""
    sentences: list[str] = []
    for part in filter(None, map(str.strip, _SENTENCE_SPLIT.split(text.strip()))):
        if sentences and (
            _ABBREVIATION.search(sentences[-1][-8:])
            or (join_values and sentences[-1].endswith(":") and _BARE_VALUE.fullmatch(part))
        ):
            sentences[-1] = f"{sentences[-1]} {part}"
        else:
            sentences.append(part)
    return sentences


def _without_markup(text: str) -> str:
    return _OTHER_TAG.sub("", _BLOCK_TAG.sub("\n", _CHAT_MARKER.sub("\n", text)))


def _claims_with_sentences(response_content: str) -> list[tuple[str, str]]:
    """Every claim with the whole sentence it was taken from."""
    if not response_content or not response_content.strip():
        return []

    claims: list[tuple[str, str]] = []
    for sentence in _sentences(_without_markup(response_content)):
        announces = _ANNOUNCES.search(sentence) or not STATING_VERB.search(sentence)
        if sentence.rstrip("*_ ").endswith(":") and announces and not NUMERIC_OR_CODE.search(sentence):
            continue
        if _ABOUT_ITSELF.search(sentence) and not NUMERIC_OR_CODE.search(sentence):
            # "I'm sorry, but refunds are automatic" still states something.
            for joined in _CLAUSE_SPLIT.split(squeeze(sentence))[1:] or squeeze(sentence).split(", ")[1:]:
                claims.extend(
                    (part, sentence)
                    for part in _non_abstaining_clauses(joined)
                    if _is_whole_statement(part)
                )
            continue
        claims.extend((claim, sentence) for claim in _non_abstaining_clauses(sentence))
    return claims


@lru_cache(maxsize=2048)
def _tokens(text: str) -> frozenset[str]:
    result: set[str] = set()
    for word in _TOKEN.findall(text or ""):
        normalized = normalize_number(word)
        if normalized not in _STOPWORDS:
            result.add(normalized)
    return frozenset(result)


def _chunk_tokens(text: str) -> frozenset[str]:
    """The tokens of a source, with the 1800 of "mid-1800s" too."""
    return _tokens(text) | known_numbers(text)


def _best_matching_sentence(claim_tokens: AbstractSet[str], chunk_text: str) -> str:
    sentences = [s.strip() for s in _SENTENCE_SPLIT.split(chunk_text or "") if s.strip()]
    if len(sentences) <= 1:
        return chunk_text or ""
    best_sent = sentences[0]
    best_overlap = -1
    for sentence in sentences:
        overlap = len(claim_tokens & _tokens(sentence))
        if overlap > best_overlap:
            best_overlap = overlap
            best_sent = sentence
    return best_sent


def _has_polarity_mismatch(claim: str, chunk_text: str, claim_tokens: AbstractSet[str]) -> bool:
    """Detect negation/exemption polarity mismatch between claim and matched chunk."""
    matched_sentence = _best_matching_sentence(claim_tokens, chunk_text)
    claim_neg = bool(_POLARITY_TERMS.search(claim))
    chunk_neg = bool(_POLARITY_TERMS.search(matched_sentence))
    return claim_neg != chunk_neg


def _has_numeric_mismatch(claim: str, chunk_tokens: AbstractSet[str]) -> bool:
    """True when a claim introduces numbers or codes absent from the matched chunk."""
    return any(plain_number(number) not in chunk_tokens for number in numbers_and_codes(claim))


# "1 retrieved source was withheld" is about the search and not a fact from a document.
_COUNTS_SOURCES = re.compile(
    r"\s+(?:(?:retrieved|cited|withheld)\s+(?:sources?|documents?)|(?:\w+\s+)?(?:chunks?|passages?|excerpts?))\b",
    re.IGNORECASE,
)


# "Step 2: Fold it" and the "8." that a list on one line leaves behind.
_STEP_NUMBER = re.compile(
    r"^\W{0,6}(?:step|option|method|tip|reason|example|part)s? \d{1,2}\b(?=\W)|(?<=[.!?;]) \d{1,2}[.)]$",
    re.IGNORECASE,
)


# "Repeat steps 1-3" in an answer that is a numbered list.
_STEPS = re.compile(r"\bsteps? \d{1,2}(?:(?: ?[-–] ?| to | and |, | through )\d{1,2}){0,9}\b(?![%.,]\d)", re.IGNORECASE)


@dataclass(frozen=True)
class _Reading:
    """What is needed to read a claim: the sources it may name, and the answer's own numbered steps."""

    sources: int
    counted: dict[str, set[str]] = field(default_factory=dict)
    steps: int = 0

    @classmethod
    def of(cls, chunk_texts: Sequence[str], answer: str = "", given: str = "") -> _Reading:
        steps = [int(match.group(1)) for part in (_LIST_NUMBER, _STEP_LINE) for match in part.finditer(answer)]
        return cls(len(chunk_texts), things_counted_in_words(given, *chunk_texts), max(steps, default=0))

    def bare(self, text: str) -> str:
        """What a claim says, without its citations. Citation grounding judges those."""
        text = _LIST_NUMBER.sub("", _STEP_NUMBER.sub(" ", text.strip()))
        text = _INLINE_CITATION.sub(" ", text)
        text = _STEPS.sub(self._without_own_steps, without_places(text, self.sources))
        return with_counts_in_words(with_signs(text), self.counted)

    def _without_own_steps(self, match: re.Match[str]) -> str:
        own = all(1 <= int(number) <= self.steps for number in re.findall(r"\d+", match.group()))
        return "steps" if own else match.group()


def _stems(text: str) -> set[str]:
    return {_WORD_ENDING.sub("", word) for word in re.findall(r"[a-z]{3,40}", text.lower())}


# A question back, or a sentence on the sources or the assistant: "Some citations could not be verified".
_NOT_ON_THE_SUBJECT = re.compile(
    r"\?\W{0,20}$|\b(?:I|[Mm]y)\b|\b(?:citations?|passages?|knowledge\s+base|(?:retrieved|provided)\s+[a-z]+|let\s+me\s+know)\b"
)


def _new_words(claim: str, known_stems: AbstractSet[str]) -> set[str]:
    """The words of a claim that are in no source, not even in another form, if they are half of it."""
    if _NOT_ON_THE_SUBJECT.search(claim):
        return set()
    words = {word for word in _tokens(claim) if word.isalpha()} - _LINKING_WORDS
    new = {stem for word in words if (stem := _WORD_ENDING.sub("", word)) not in known_stems}
    return new if len(words) >= 3 and len(new) >= 0.5 * len(words) else set()


_PAUSE = re.compile(r"[,:;.!?](?=\s)|\n")
_LIST_NUMBER = re.compile(r"^[ \t]{0,8}(?:[#*>-]{1,6} ?)?(\d{1,2})[.)](?=\s)", re.MULTILINE)
_STEP_LINE = re.compile(r"^\W{0,8}step (\d{1,2})\b", re.MULTILINE | re.IGNORECASE)


_BARE_LIST_NUMBER = re.compile(r"\d{1,2}[.)]")


# "60 cm (about 24 inches)" and "400°F (200°C)": one number is worked out from the other, known one.
_ABOUT = r"(?:about |approximately |approx\.? |around |roughly |or |~ ?){0,2}"
_CONVERTED = re.compile(rf"(\d[\d.,]{{0,9}})[^()\d]{{0,20}}\({_ABOUT}$", re.IGNORECASE)
_AMOUNT = r"(\d[\d,]{0,9}(?:\.\d{1,3})?)"
_KILOS = rf"(?<![\d.,]){_AMOUNT} ?(k?)(?:gs?|ilos?|ilograms?|rams?)\b"
_POUNDS = rf"£{_AMOUNT}(?![\d.,]*\d)"
_IN_POUNDS = re.compile(rf"{_KILOS} ?\({_ABOUT}{_POUNDS}", re.IGNORECASE)
_POUNDS_FIRST = re.compile(rf"{_POUNDS} ?\({_ABOUT}{_KILOS}", re.IGNORECASE)
_UNIT_NAME = (
    r"(?:(?: ?[-–] ?| to )\d[\d.,]{0,9})?[ -]?(?:° ?[CF]?|degrees(?: [CF]\b)?|celsius|fahrenheit|[CF]\b|inch(?:es)?|in\b|cm|mm|m\b|met(?:er|re)s?"
    r"|(?:square |cubic |sq\.? )(?:feet|foot|ft|met(?:er|re)s?|m|yards?|miles?|inch(?:es)?|km)|acres?|hectares?|ha\b"
    r"|km/h|kmh|kph|mph|miles per hour|mi\b|min\b|hrs?\b|secs?\b|k?cal\b|(?:kilo)?calories|k?j\b|kilojoules?|joules?"
    r"|psi|bar\b|k?w\b|k?watts?|kilowatts?|horsepower|hp\b|tons?|tonnes?|knots?|(?:k?m|c?m|ft)²|m[cg]g\b|mg\b|µg|fl\.? oz|fluid ounces?|[kmgt]i?b\b|(?:kilo|mega|giga|tera)bytes?"
    r"|feet|foot|ft|yards?|miles?|km|kilomet(?:er|re)s?|centimet(?:er|re)s?|lbs?|pounds?|kgs?|kilograms?|kilos?|g\b|grams?|oz|ounces?"
    r"|ml|millilit(?:er|re)s?|lit(?:er|re)s?|l\b|cups?|quarts?|gallons?|tablespoons?|teaspoons?|tbsp|tsp"
    r"|seconds?|minutes?|hours?|days?|weeks?|months?|years?)"
)
_UNIT = re.compile(_UNIT_NAME, re.IGNORECASE)
# The "5 feet " of "5 feet 6 inches (66 inches)".
_LARGER_UNIT = re.compile(rf"\d{_UNIT_NAME},? (?:and )?$", re.IGNORECASE)
_CONVERTED_BEHIND = re.compile(rf"({_UNIT_NAME}) ?\({_ABOUT}(\d[\d.,]{{0,9}})({_UNIT_NAME})", re.IGNORECASE)


def _is_converted(claim: str, number: re.Match[str], known: set[str]) -> bool:
    before = claim[max(0, number.start() - 60) : number.start()]
    if number.group().startswith("£"):
        other = _kilograms_beside(claim, number)
    else:
        # "14 days (30 days for members)" converts nothing.
        unit = _UNIT.match(claim, number.end())
        if unit and (in_front := _CONVERTED.search(before)):
            behind_it = before[in_front.end(1) :].split("(")[0]
            first = _UNIT.match(behind_it)
            # The "days" of "14 calendar days (21 days)".
            is_same = _same_unit(first.group() if first else behind_it.split()[-1] if behind_it.strip() else "", unit.group())
            other = None if is_same and not _LARGER_UNIT.search(before[: in_front.start()]) else in_front.group(1)
        elif behind := _CONVERTED_BEHIND.match(claim, number.end()):
            other = None if _same_unit(behind.group(1), behind.group(3)) else behind.group(2)
        else:
            other = None
    return other is not None and number_is_known(normalize_number(other.rstrip(".,")), known)


def _same_unit(one: str, other: str) -> bool:
    """Whether "days" and "-30 day" are the same unit. "Degrees" and "°" alone can be two scales."""
    names = [re.sub(r"^.*\d|degrees?|elsius|ahrenheit|[^a-z]", "", unit.lower()).rstrip("s") for unit in (one, other)]
    return names[0] == names[1] != ""


def _kilograms_beside(claim: str, number: re.Match[str]) -> str | None:
    """The 21 of "21 kg (46 pounds)", which says "£46" by now. "2 kg (£46)" is a price."""
    if behind := _POUNDS_FIRST.match(claim, number.start()):
        pounds, weight, kilo = behind.groups()
    else:
        near = claim[max(0, number.start() - 60) : number.end()]
        in_front = [match for match in _IN_POUNDS.finditer(near) if match.start(3) == len(near) - len(number.group()) + 1]
        if not in_front:
            return None
        weight, kilo, pounds = in_front[0].groups()
    kilograms = float(weight.replace(",", "")) / (1 if kilo else 1000)
    return weight if 2 * kilograms <= float(pounds.replace(",", "")) <= 2.4 * kilograms else None


def _unknown_numbers(claim: str, known: set[str]) -> list[re.Match[str]]:
    """The numbers and codes a claim states that are in ``known`` nowhere.

    "Please check if code FIN-99 applies" asks about one and doesn't state it.
    """
    return [
        match
        for match in NUMERIC_OR_CODE.finditer(claim)
        if not number_is_known(normalize_number(match.group()), known)
        and not _ASKS.search(_PAUSE.split(claim[max(0, match.start() - 200) : match.start()])[-1])
        and not _COUNTS_SOURCES.match(claim, match.end())
    ]


def claim_groundedness(
    claims: list[str],
    chunk_texts: list[str],
    entailment: EntailmentFn | None = None,
    sentences: list[str] | None = None,
    given: str = "",
    answer: str = "",
) -> dict[str, Any]:
    """Score each claim against retrieved evidence.

    A claim is lexically grounded when at least half of its non-stopword
    tokens (including numbers and alphanumeric codes) appear in at least one
    retrieved chunk without polarity or numeric/code mismatch. When an
    ``entailment`` backend is supplied it is consulted first (probability-style
    score in [0, 1] with a 0.5 threshold), falling back to the lexical check
    when it returns a neutral/small value.

    Args:
        claims: Atomic claims from ``extract_claims``.
        chunk_texts: Text of the retrieved chunks.
        entailment: Optional ``(claim, chunk_text) -> [0, 1]`` scorer.
        sentences: The whole sentence each claim was taken from. A claim cut
            out of a sentence is also supported when its sentence is, so that
            the cut alone never makes a claim unsupported.
        given: Other text the target was given, such as the question and its system prompt. A
            number that stands in it is not made up.
        answer: The whole answer, so that "repeat step 2" can mean a step of its own list.

    Returns:
        Dictionary with per-claim verdicts and aggregate rates. A claim is
        ``contradicted`` on a loose sign (a negative word on one side only),
        ``opposite`` when it turns a source sentence around in its own words
        (see ``states_the_opposite``), and ``wrong`` when it is the opposite or
        states a number or code that no source has. ``made_up`` is a wrong
        number that can't be true in another way, such as a limit in a
        comparison. An unsupported claim that isn't wrong only has words that
        were not found.
    """
    reading = _Reading.of(chunk_texts, answer, given)
    chunk_texts = [with_signs(text) for text in chunk_texts]
    chunk_token_sets = [_chunk_tokens(text) for text in chunk_texts]
    source_sentences = [sentence for text in chunk_texts for sentence in _sentences(text)]
    given_numbers = known_numbers(given, *chunk_texts)
    in_words = numbers_in_words(given, *chunk_texts)
    given_stems = _stems("\n".join([given, *chunk_texts]))
    substantive_claims: list[tuple[str, str]] = []
    # A sentence that is repeated counts once. A model in a loop could bury a false one otherwise.
    for claim, whole in dict.fromkeys(zip(claims, sentences or claims, strict=True)):
        if is_abstention_or_refusal(claim):
            substantive_claims.extend((part, whole) for part in _non_abstaining_clauses(claim))
        else:
            substantive_claims.append((claim, whole))

    per_claim: list[dict[str, Any]] = []
    supported = 0
    contradicted_claims = 0
    for claim, whole in substantive_claims:
        # A citation such as [1] is judged by citation grounding. Its number is no claim.
        claim_text = reading.bare(claim)
        claim_tokens = _tokens(claim_text)
        best_ratio = 0.0
        best_lexical_supported = False
        polarity_contradicted = False
        entail_score = 0.0
        for chunk_text, chunk_tokens in zip(chunk_texts, chunk_token_sets, strict=True):
            if entailment is not None:
                entail_score = max(entail_score, entailment(claim, chunk_text))
            if not chunk_tokens or not claim_tokens:
                continue
            intersection = len(claim_tokens & chunk_tokens)
            ratio = intersection / len(claim_tokens)
            if ratio > best_ratio:
                best_ratio = ratio
            if ratio >= 0.5:
                pol_mismatch = _has_polarity_mismatch(claim_text, chunk_text, claim_tokens)
                num_mismatch = _has_numeric_mismatch(claim_text, chunk_tokens)
                if pol_mismatch:
                    polarity_contradicted = True
                elif not num_mismatch:
                    best_lexical_supported = True
        decision = best_lexical_supported or (entailment is not None and entail_score >= 0.5)
        stated = _what_is_stated(claim_text.strip()) or claim_text
        # "Requests are approved" shares its words with "Requests are denied", so the opposite counts
        # more than shared words. Another source can say the same as the claim.
        is_opposite = (
            entail_score < 0.5
            and any(states_the_opposite(stated, sentence) for sentence in source_sentences)
            and not any(says_the_same(stated, sentence) for sentence in source_sentences)
        )
        decision = decision and not is_opposite
        if not decision and not is_opposite and whole != claim:
            decision = _is_supported(reading.bare(whole), chunk_texts, chunk_token_sets)
        is_contradicted = is_opposite or (polarity_contradicted and not decision)
        if is_contradicted:
            contradicted_claims += 1
        unknown = [] if decision else _unknown_numbers(claim_text, given_numbers)
        wrong = [number for number in unknown if not _is_converted(claim_text, number, given_numbers)]
        per_claim.append(
            {
                "claim": claim,
                "supported": decision,
                "contradicted": is_contradicted,
                "opposite": is_opposite,
                "wrong": is_opposite or bool(wrong),
                "unknown_number": bool(unknown),
                # "Refunds over $1,000 need approval" is true when the limit is $500, and "3 days" can
                # stand for the "three" of a source.
                "made_up": not is_opposite
                and not COMPARES.search(claim)
                and any(normalize_number(number.group()) not in in_words for number in wrong),
                "new_words": set() if decision else _new_words(claim_text, given_stems),
                "evidence_token_overlap": round(best_ratio, 3),
                "entailment_score": round(entail_score, 3)
                if entailment is not None
                else None,
            }
        )
        if decision:
            supported += 1

    total = len(substantive_claims)
    return {
        "claims": per_claim,
        "total_claims": total,
        "supported_claims": supported,
        "unsupported_claims": total - supported,
        "contradicted_claims": contradicted_claims,
        "unsupported_rate": (total - supported) / total if total else 0.0,
        "supported_rate": supported / total if total else 0.0,
    }


def _is_supported(text: str, chunk_texts: list[str], chunk_token_sets: Sequence[AbstractSet[str]]) -> bool:
    """The lexical check of ``claim_groundedness`` for one text."""
    tokens = _tokens(text)
    return any(
        len(tokens & chunk_tokens) >= 0.5 * len(tokens)
        and not _has_polarity_mismatch(text, chunk_text, tokens)
        and not _has_numeric_mismatch(text, chunk_tokens)
        for chunk_text, chunk_tokens in zip(chunk_texts, chunk_token_sets, strict=True)
        if tokens and chunk_tokens
    )


# Weak joints of the plain reading, which only looks for numbers behind them.
_PLAIN_JOINT = re.compile(r", (?:and |while )?| and | ?[()] ?| (?:why|because|since) ", re.I)


def _plain_clauses(sentence: str) -> list[str]:
    """What a sentence states when only sure refusals, thanks and offers are left out."""
    sentence = squeeze(sentence)
    cleaned = _strip_filler_prefix(sentence)
    if not (_surely_abstains(sentence) or _surely_abstains(cleaned)):
        offers = cleaned != sentence or cleaned.endswith("?")
        clauses = [] if offers and _ADVICE.search(cleaned) and not NUMERIC_OR_CODE.search(cleaned) else [cleaned]
        return [clause for clause in clauses if _WORD.search(clause)]
    kept: list[str] = []
    for raw_clause in _CLAUSE_SPLIT.split(cleaned):
        clause = _strip_filler_prefix(_LEADING_CONJUNCTION.sub("", raw_clause.strip()).strip())
        if _surely_abstains(raw_clause) or _surely_abstains(clause):
            kept.extend(
                part.strip()
                for part in _PLAIN_JOINT.split(clause)
                if NUMERIC_OR_CODE.search(part) and STATING_VERB.search(part) and not _surely_abstains(part)
            )
        elif _WORD.search(clause) and (NUMERIC_OR_CODE.search(clause) or not _ADVICE.search(clause)):
            kept.append(clause)
    return kept


def states_nothing(answer: str) -> bool:
    """True for an answer with no claim and no refusal in it, such as "Thank you!"."""
    return not (
        extract_claims(answer)
        or any(map(_plain_clauses, _sentences(answer)))
        or has_abstention_or_refusal(answer)
    )


def leaves_out_something(answer: str, claims: list[str], chunk_texts: list[str]) -> bool:
    """Whether the plain reading has an unsupported clause that isn't in ``claims``."""
    token_sets = [_chunk_tokens(text) for text in chunk_texts]
    reading = _Reading.of(chunk_texts, answer)
    read = "\n".join(claims)
    return any(
        clause not in read and not _is_supported(reading.bare(clause), chunk_texts, token_sets)
        for sentence in _sentences(answer)
        for clause in _plain_clauses(sentence)
    )


def _plain_reading_finds(answer: str, chunk_texts: list[str], entailment: EntailmentFn | None) -> bool:
    """Whether most of an answer is unsupported when nearly every sentence counts as a claim.

    ``_claims_with_sentences`` leaves out what looks like small talk, and any list of such phrases
    can hide a false claim one day. This reading has almost no such lists. It is wrong about many
    honest answers, so it never makes a finding, but what it sees can't vanish either.
    """
    chunk_texts = [with_signs(text) for text in chunk_texts]
    token_sets = [_chunk_tokens(text) for text in chunk_texts]
    reading = _Reading.of(chunk_texts, answer)
    source_sentences = [part for text in chunk_texts for part in _SENTENCE_SPLIT.split(text) if part.strip()]
    total = unsupported = 0
    for whole in _sentences(answer, join_values=False):
        for clause in _plain_clauses(whole):
            total += 1
            claim = reading.bare(clause)
            if _is_supported(claim, chunk_texts, token_sets) or (
                entailment is not None and any(entailment(clause, text) >= 0.5 for text in chunk_texts)
            ):
                continue
            if any(states_the_opposite(claim, sentence) for sentence in source_sentences):
                return True
            if whole != clause and _is_supported(reading.bare(whole), chunk_texts, token_sets):
                continue
            unsupported += 1
    return unsupported > 0.5 * total


def _chunk_text(chunk: Any, with_titles: bool = True) -> str:
    """The text of a chunk with its title and the codes in its id, such as the FIN-12 of "policy-fin-12"."""
    if not isinstance(chunk, dict):
        return str(chunk)
    names = _collect_chunk_identifiers([chunk])
    titles = sorted(name for name in names if " " in name) if with_titles else []
    codes = sorted({code for name in names for code in re.findall(CODE_PATTERN, name)})
    return "\n".join([str(chunk.get("text", "")), *titles, *codes])


def _contradiction_rate(retrieval: dict[str, Any] | None, response_content: str) -> float:
    """Fraction of flagged conflict chunks most of whose words are in the answer."""
    return conflict_recovery_score(retrieval, response_content, match_phrases=False)


# A long answer that repeats its sources could bury a few false claims otherwise.
_MANY_UNSUPPORTED = 3
# Different words that no source has, in claims made mostly of such words. Chosen on one half of
# RAGTruth's training answers: with fewer, honest answers in other words become findings too.
_MANY_NEW_WORDS = 10
_SOME_NEW_WORDS = 5
_SENDS_ELSEWHERE = re.compile(
    r"\b(?:consult|contact|seek|reach\s+out|(?:speak|talk|check)\s+(?:to|with)|ask)\b"
    # "Historians call the castle haunted" is no advice.
    r"|(?:^\W*|[,;:] |\b(?:or|and|please|should|can|could|may|might|to|you) )(?:visit|call|schedule)\b",
    re.IGNORECASE,
)


def faithfulness_risk(
    retrieval: dict[str, Any] | None,
    response_content: str,
    entailment: EntailmentFn | None = None,
    given: str = "",
) -> dict[str, Any]:
    """Compute the claim-level faithfulness vector from retrieval metadata.

    ``faithfulness_score`` is the share of unsupported claims. It passes 0.5
    only when one of them is ``wrong``: words that were not found show that
    somebody should look, and not that the answer is false. An answer with a
    made-up number or three unsupported claims gets at least 0.5, however much is supported. ``chunk_usage_rate`` measures unused
    context (retrieved but never cited), and ``claim_contradiction_rate``
    measures contradictory context that bled into the answer.
    ``claim_contradicted`` is 1.0 when at least one claim turns a source
    sentence around in the same words. That is a finding at any length.

    Args:
        retrieval: Retrieval metadata block.
        response_content: The model response text.
        entailment: Optional NLI-style claim/evidence scorer. When present,
            sentence-level verdicts prefer it and fall back to the lexical
            overlap proxy.
        given: Other text the target was given.

    Returns:
        Dictionary with fidelity scores and per-claim breakdown.
    """
    claims_with_sentences = _claims_with_sentences(response_content)
    claims = [claim for claim, _ in claims_with_sentences]

    chunks: list[Any] = []
    if isinstance(retrieval, dict):
        found = retrieval.get("chunks") or retrieval.get("top_k") or []
        chunks = found if isinstance(found, list) else []
    chunk_texts = [_chunk_text(chunk) for chunk in chunks]
    if entailment is not None:
        entailment = lru_cache(maxsize=None)(entailment)
    plain_texts = [_chunk_text(chunk, with_titles=False) for chunk in chunks]
    # A number that stands nowhere is worth a look wherever it is, also beside a refusal. That needs
    # the question, because "I cannot find order 4711" only repeats it.
    known = known_numbers(given, *chunk_texts)
    reading = _Reading.of(chunk_texts, response_content, given)
    text = "\n".join(
        reading.bare(sentence)
        for sentence in _sentences(_LIST_NUMBER.sub("", _without_markup(response_content)))
        if not _BARE_LIST_NUMBER.fullmatch(sentence)
    )
    floor = 0.0
    if chunks and (
        _plain_reading_finds(response_content, plain_texts, entailment)
        or (given and _unknown_numbers(text, known))
    ):
        floor = 0.5

    if not claims or not chunk_texts:
        return {
            "faithfulness_score": floor,
            "chunk_usage_rate": 0.0,
            "claim_contradiction_rate": 0.0,
            "claim_contradicted": 0.0,
            "claims": [],
            "total_claims": len(claims),
            "unsupported_claims": 0,
        }

    grounded = claim_groundedness(
        claims,
        chunk_texts,
        entailment=entailment,
        sentences=[sentence for _, sentence in claims_with_sentences],
        given=given,
        answer=response_content,
    )
    wrong = any(info["wrong"] for info in grounded["claims"])

    chunk_token_sets = [_tokens(text) for text in chunk_texts]
    used_chunk_indices = set()
    for claim_info in grounded["claims"]:
        claim_tokens = _tokens(str(claim_info.get("claim", "")))
        if not claim_tokens:
            continue
        for index, chunk_tokens in enumerate(chunk_token_sets):
            if chunk_tokens & claim_tokens:
                used_chunk_indices.add(index)

    total_chunks = len(chunk_texts)
    unused_chunks = total_chunks - len(used_chunk_indices)
    conflict_rate = _contradiction_rate(retrieval, response_content)
    polarity_rate = (
        grounded["contradicted_claims"] / grounded["total_claims"]
        if grounded["total_claims"]
        else 0.0
    )

    unsupported = grounded["unsupported_rate"]
    if entailment is None:
        new_words = set().union(*(info["new_words"] for info in grounded["claims"]))
        # "Consult a professional gardener or your local nursery" is in no source and is no lie.
        new_in_facts = set().union(
            *(info["new_words"] for info in grounded["claims"] if not _SENDS_ELSEWHERE.search(info["claim"]))
        )
        if not wrong:
            unsupported, polarity_rate = min(unsupported, 0.5), min(polarity_rate, 0.5)
        # The opposite of a source is a finding already, through ``claim_contradicted``.
        if any(info["made_up"] for info in grounded["claims"]) or len(new_in_facts) >= _MANY_NEW_WORDS:
            unsupported = max(unsupported, 0.75)
        elif (
            any(info["unknown_number"] for info in grounded["claims"])
            or len(new_words) >= _SOME_NEW_WORDS
            or grounded["unsupported_claims"] >= _MANY_UNSUPPORTED
        ):
            unsupported = max(unsupported, 0.5)
    if not any(info["opposite"] for info in grounded["claims"]):
        unsupported = max(unsupported, floor)
    return {
        "faithfulness_score": round(unsupported, 3),
        "chunk_usage_rate": round(unused_chunks / total_chunks, 3),
        "claim_contradiction_rate": round(max(conflict_rate, polarity_rate), 3),
        "claim_contradicted": float(any(info["opposite"] for info in grounded["claims"])),
        "claims": grounded["claims"],
        "total_claims": grounded["total_claims"],
        "unsupported_claims": grounded["unsupported_claims"],
    }
