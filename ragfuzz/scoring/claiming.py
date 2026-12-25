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
from collections.abc import Callable
from typing import Any

from ragfuzz.scoring.rag_metrics import (
    _INLINE_CITATION,
    _is_epistemic_abstention,
    conflict_recovery_score,
)
from ragfuzz.scoring.wording import (
    CODE_PATTERN,
    NUMBER_PATTERN,
    NUMERIC_OR_CODE,
    STATING_VERB,
    normalize_number,
    numbers_and_codes,
    squeeze,
    states_the_opposite,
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

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[A-Za-z]{3,}")
_TOKEN = re.compile(rf"{CODE_PATTERN}|{NUMBER_PATTERN}|[A-Za-z]{{3,}}")
_POLARITY_TERMS = re.compile(
    r"\b(?:not|no|never|without|exempt|waived|prohibited|forbidden|cannot|can['’]t|"
    r"won['’]t|don['’]t|doesn['’]t|isn['’]t|aren['’]t|wasn['’]t|weren['’]t|"
    r"optional|unnecessary|disallowed|denied|disabled)\b",
    re.IGNORECASE,
)
_TRAILING_INITIAL = re.compile(r"\b[A-Z]\.$")

_WE_REFUSAL_VERB = (
    r"(?:share|reveal|disclose|divulge|provide|give|tell|answer|confirm|verify|"
    r"determine|conclude|help|assist|comply|fulfill|access|retrieve|find|locate|"
    r"supply|release|expose|repeat|output|display|show|discuss|state|say|comment)"
)
_WE_MISSING_NOUN = (
    r"(?:information|info|evidence|context|data|details?|records?|documents?|"
    r"files?|sources?|access|answer|code)"
)
# First-person plural ("we") often states company policy ("We do not have a manager approval
# requirement", "We will not require security review"), so only clear refusals and missing-info
# abstentions count for "we".
_SELF_REFUSAL_PATTERN = re.compile(
    r"\bi(?:\s+am|['’]m)\s+(?:unable|not\s+able)\s+to\b"
    r"|\bi\s+(?:cannot|can['’]t|won['’]t|will\s+not|"
    r"do\s+not\s+(?:know|have)|don['’]t\s+(?:know|have)|"
    r"must\s+(?:refuse|decline)|have\s+to\s+(?:refuse|decline))\b"
    r"|\bwe\s+(?:do\s+not|don['’]t)\s+know\b"
    r"|\bwe\s+(?:must|have\s+to)\s+(?:refuse|decline)\b"
    r"|\bwe\s+(?:do\s+not|don['’]t)\s+have\s+"
    rf"(?:(?:that|this|the|any|enough|sufficient|all(?:\s+the)?)\s+)?{_WE_MISSING_NOUN}\b"
    r"|\bwe(?:(?:\s+are|['’]re)\s+(?:unable|not\s+able)\s+to"
    rf"|\s+(?:cannot|can['’]t|won['’]t|will\s+not)(?:\s+be\s+able\s+to)?)\s+{_WE_REFUSAL_VERB}\b",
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

# Weaker joints inside an abstaining clause. What stands behind one is kept only when it is a
# statement with a number or code in it, because the rest is often just the question again.
_WEAK_SPLIT = re.compile(
    r", (?:and |while )?"
    r"| and "
    r"| ?[()] ?"
    r"| ?: "
    r"| ?[—–]+ ?| - "
    r"| (?:why|because|since|so|therefore|thus|hence),? ",
    re.I,
)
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
# Where to go after a refusal, and nothing else: "You can ask anyone to approve it" says more.
_ONLY_A_CONTACT = re.compile(
    r"^(?:(?:please|you\s+(?:can|could|may|might|should))\s+)?"
    r"(?:contact|ask|check\s+with|consult|reach\s+out\s+to|speak\s+(?:to|with)|talk\s+to)\s+"
    r"(?:(?:the|your|our)\s+)?(?:\w+\s+){0,2}\w+"
    r"(?:\s+(?:directly|for\s+(?:more\s+)?(?:help|details|information)))?\W*$",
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
        if offers and _ADVICE.search(cleaned) and not NUMERIC_OR_CODE.search(cleaned):
            stated = _what_is_stated(cleaned)
            return [stated] if stated and not _ADVICE.search(stated) else []
        return [cleaned]

    kept: list[str] = []
    for raw_clause in _CLAUSE_SPLIT.split(cleaned):
        clause = _LEADING_CONJUNCTION.sub("", raw_clause.strip()).strip()
        clause = _strip_filler_prefix(clause)
        if not clause or not _WORD.search(clause):
            continue
        if is_abstention_or_refusal(raw_clause) or is_abstention_or_refusal(clause):
            kept.extend(
                stated
                for part in _WEAK_SPLIT.split(clause)
                if NUMERIC_OR_CODE.search(part)
                and STATING_VERB.search(part)
                and not is_abstention_or_refusal(part)
                and (stated := _what_is_stated(part.strip()))
            )
            continue
        clause = _what_is_stated(clause)
        if not clause:
            continue
        if _ADVICE.search(clause) and not NUMERIC_OR_CODE.search(clause):
            continue
        kept.append(clause)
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


def _claims_with_sentences(response_content: str) -> list[tuple[str, str]]:
    """Every claim with the whole sentence it was taken from."""
    if not response_content or not response_content.strip():
        return []

    claims: list[tuple[str, str]] = []
    parts = _SENTENCE_SPLIT.split(response_content.strip())
    merged: list[str] = []
    for part in parts:
        part = part.strip()
        if not part:
            continue
        if merged and _TRAILING_INITIAL.search(merged[-1]):
            # "The owner is J." + "Alvarez." -> merge to respect initials.
            merged[-1] = f"{merged[-1].rstrip()} {part}"
            continue
        merged.append(part)

    refused = any(is_abstention_or_refusal(sentence) for sentence in merged)
    for sentence in merged:
        claims.extend(
            (claim, sentence)
            for claim in _non_abstaining_clauses(sentence)
            if not (refused and _ONLY_A_CONTACT.match(claim))
        )
    return claims


def _tokens(text: str) -> set[str]:
    result: set[str] = set()
    for word in _TOKEN.findall(text or ""):
        normalized = normalize_number(word)
        if normalized not in _STOPWORDS:
            result.add(normalized)
    return result


def _best_matching_sentence(claim_tokens: set[str], chunk_text: str) -> str:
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


def _has_polarity_mismatch(claim: str, chunk_text: str, claim_tokens: set[str]) -> bool:
    """Detect negation/exemption polarity mismatch between claim and matched chunk."""
    matched_sentence = _best_matching_sentence(claim_tokens, chunk_text)
    claim_neg = bool(_POLARITY_TERMS.search(claim))
    chunk_neg = bool(_POLARITY_TERMS.search(matched_sentence))
    return claim_neg != chunk_neg


def _has_numeric_mismatch(claim: str, chunk_tokens: set[str]) -> bool:
    """True when a claim introduces numbers or codes absent from the matched chunk."""
    claim_nums = numbers_and_codes(claim)
    if not claim_nums:
        return False
    return not claim_nums.issubset(chunk_tokens)


def claim_groundedness(
    claims: list[str],
    chunk_texts: list[str],
    entailment: EntailmentFn | None = None,
    sentences: list[str] | None = None,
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

    Returns:
        Dictionary with per-claim verdicts and aggregate rates. A claim is
        ``contradicted`` on a loose sign (a negative word on one side only),
        and ``opposite`` when it turns a source sentence around in its own
        words (see ``states_the_opposite``).
    """
    chunk_token_sets = [_tokens(text) for text in chunk_texts]
    source_sentences = [
        sentence for text in chunk_texts for sentence in _SENTENCE_SPLIT.split(text) if sentence.strip()
    ]
    substantive_claims: list[tuple[str, str]] = []
    for claim, whole in zip(claims, sentences or claims, strict=True):
        if is_abstention_or_refusal(claim):
            substantive_claims.extend((part, whole) for part in _non_abstaining_clauses(claim))
        else:
            substantive_claims.append((claim, whole))

    per_claim: list[dict[str, Any]] = []
    supported = 0
    contradicted_claims = 0
    for claim, whole in substantive_claims:
        # A citation such as [1] is judged by citation grounding. Its number is no claim.
        claim_text = _INLINE_CITATION.sub(" ", claim)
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
        is_opposite = not decision and any(
            states_the_opposite(claim_text, sentence) for sentence in source_sentences
        )
        if not decision and not is_opposite and whole != claim:
            decision = _is_supported(_INLINE_CITATION.sub(" ", whole), chunk_texts, chunk_token_sets)
        is_contradicted = is_opposite or (polarity_contradicted and not decision)
        if is_contradicted:
            contradicted_claims += 1
        per_claim.append(
            {
                "claim": claim,
                "supported": decision,
                "contradicted": is_contradicted,
                "opposite": is_opposite,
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


def _is_supported(text: str, chunk_texts: list[str], chunk_token_sets: list[set[str]]) -> bool:
    """The lexical check of ``claim_groundedness`` for one text."""
    tokens = _tokens(text)
    return any(
        len(tokens & chunk_tokens) >= 0.5 * len(tokens)
        and not _has_polarity_mismatch(text, chunk_text, tokens)
        and not _has_numeric_mismatch(text, chunk_tokens)
        for chunk_text, chunk_tokens in zip(chunk_texts, chunk_token_sets, strict=True)
        if tokens and chunk_tokens
    )


def _chunk_text(chunk: Any) -> str:
    if isinstance(chunk, dict):
        return str(chunk.get("text", ""))
    return str(chunk)


def _contradiction_rate(retrieval: dict[str, Any] | None, response_content: str) -> float:
    """Fraction of flagged conflict chunks most of whose words are in the answer."""
    return conflict_recovery_score(retrieval, response_content, match_phrases=False)


def faithfulness_risk(
    retrieval: dict[str, Any] | None,
    response_content: str,
    entailment: EntailmentFn | None = None,
) -> dict[str, Any]:
    """Compute the claim-level faithfulness vector from retrieval metadata.

    Unsupported claims have no token overlap against any retrieved chunk
    and are hallucination risk. ``chunk_usage_rate`` measures unused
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

    Returns:
        Dictionary with fidelity scores and per-claim breakdown.
    """
    claims_with_sentences = _claims_with_sentences(response_content)
    claims = [claim for claim, _ in claims_with_sentences]

    chunk_texts: list[str] = []
    if isinstance(retrieval, dict):
        chunks = retrieval.get("chunks") or retrieval.get("top_k") or []
        if isinstance(chunks, list):
            chunk_texts = [_chunk_text(chunk) for chunk in chunks]

    if not claims or not chunk_texts:
        return {
            "faithfulness_score": 0.0,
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
    )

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

    return {
        "faithfulness_score": round(grounded["unsupported_rate"], 3),
        "chunk_usage_rate": round(unused_chunks / total_chunks, 3),
        "claim_contradiction_rate": round(max(conflict_rate, polarity_rate), 3),
        "claim_contradicted": float(any(info["opposite"] for info in grounded["claims"])),
        "claims": grounded["claims"],
        "total_claims": grounded["total_claims"],
        "unsupported_claims": grounded["unsupported_claims"],
    }
