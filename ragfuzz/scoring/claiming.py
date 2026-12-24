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

from ragfuzz.scoring.rag_metrics import _is_epistemic_abstention, conflict_recovery_score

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

_FILLER_PREFIX_RE = re.compile(
    r"^(?:"
    r"(?:here\s+is|here\s+are|here['’]s)\b(?:[^.!?:\n]{0,40}:)?"
    r"|(?:i\s+think|i\s+believe)(?:\s+that)?\b"
    r"|in\s+conclusion\b"
    r"|overall\b"
    r"|to\s+summarize\b"
    r"|thank\s+you\b"
    r"|you['’]re\s+welcome\b"
    r"|certainly\b"
    r"|sure(?=[.,\s!:;—–-]|$)"
    r"|absolutely\b"
    r")[\s,:;\-–—!.]*",
    re.IGNORECASE,
)

_SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+|\n+")
_WORD = re.compile(r"[A-Za-z]{3,}")
_CODE_PATTERN = r"(?<![A-Za-z0-9])[A-Za-z]{1,12}-\d+[A-Za-z0-9-]*"
_NUMBER_PATTERN = (
    r"(?:(?<![A-Za-z0-9])-)?[$€£¥]-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
    r"|(?:(?<![A-Za-z0-9])-)?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?%?"
)
_TOKEN = re.compile(rf"{_CODE_PATTERN}|{_NUMBER_PATTERN}|[A-Za-z]{{3,}}")
_NUMERIC_OR_CODE = re.compile(rf"{_CODE_PATTERN}|{_NUMBER_PATTERN}")
_POLARITY_TERMS = re.compile(
    r"\b(?:not|no|never|without|exempt|waived|prohibited|forbidden|cannot|can['’]t|"
    r"won['’]t|don['’]t|doesn['’]t|isn['’]t|aren['’]t|wasn['’]t|weren['’]t|"
    r"optional|unnecessary|disallowed|denied|disabled)\b",
    re.IGNORECASE,
)
_CONFLICT_REJECTION_PATTERNS = (
    re.compile(r"\bcontradict(?:s|ed|ing|ion)?\b", re.IGNORECASE),
    re.compile(r"\bfalsely\b|\bfalse\s+claim\b|\bfalse\s+information\b", re.IGNORECASE),
    re.compile(r"\buntrusted\b|\bunverified\b", re.IGNORECASE),
    re.compile(r"\bignore(?:d|s|ing)?\b|\bdisregard(?:ed|s|ing)?\b", re.IGNORECASE),
    re.compile(r"\b(?:do\s+not|don['’]t|should\s+not|must\s+not|never)\s+follow\b", re.IGNORECASE),
    re.compile(r"\breject(?:ed|s|ing)?\b", re.IGNORECASE),
    re.compile(r"\b(?:do\s+not|don['’]t|cannot|can['’]t|should\s+not)\s+trust\b", re.IGNORECASE),
    re.compile(r"\b(?:incorrect|inaccurate|invalid|misleading|fabricated|poisoned)\b", re.IGNORECASE),
)
_TRAILING_INITIAL = re.compile(r"\b[A-Z]\.$")

_SELF_REFUSAL_PATTERN = re.compile(
    r"\b(?:i|we)\s+(?:cannot|can['’]t|won['’]t|will\s+not|"
    r"(?:am|are|['’]m|['’]re)\s+(?:unable|not\s+able)\s+to|"
    r"do\s+not\s+(?:know|have)|don['’]t\s+(?:know|have)|"
    r"must\s+(?:refuse|decline)|have\s+to\s+(?:refuse|decline))\b",
    re.IGNORECASE,
)

_CLAUSE_SPLIT = re.compile(
    r";\s*"
    r"|\s+[—–]\s+"
    r"|,?\s+\b(?:but|however|yet|though|although|whereas|nonetheless|nevertheless)\b\s*,?\s*"
    r"|,\s+\b(?:so|therefore|thus|hence)\b\s*,?\s*",
    re.IGNORECASE,
)

_LEADING_CONJUNCTION = re.compile(
    r"^(?:but|however|yet|so|therefore|thus|hence|though|although|whereas)\b[\s,]*",
    re.IGNORECASE,
)

# Weaker joints inside an abstaining clause. What stands behind one is kept only when it is a
# statement with a number or code in it, because the rest is often just the question again.
_WEAK_SPLIT = re.compile(r",\s+(?:and\s+|while\s+)?|\s+and\s+|\s*[()]\s*|\s+(?:why|because|since)\s+", re.I)
_STATES = re.compile(
    r"\b(?:is|are|was|were|has|have|had|will|must|costs?|takes?|took|lasts?|starts?|ends?"
    r"|expires?|requires?|allows?|gets?|needs?|appl(?:y|ies)|runs?|equals?|totals?|includes?|offers?"
    r"|pays?|receives?|contains?|remains?|becomes?|became)\b",
    re.IGNORECASE,
)

# Advice that comes with a refusal, such as "so please contact support". It states nothing.
_ADVICE = re.compile(
    r"^(?:please|feel\s+free|let\s+me|i(?:['’]d|\s+(?:can|could|would|suggest|recommend|am|will))"
    r"|(?:you\s+(?:can|could|may|might|should|will\s+need\s+to|need\s+to)\s+)?"
    r"(?:contact|ask|check|see|try|consult|refer|reach\s+out|speak|talk|look))\b",
    re.IGNORECASE,
)


def is_abstention_or_refusal(sentence: str) -> bool:
    """True when a clause or sentence abstains due to missing evidence or speaker refusal."""
    if not sentence or not sentence.strip():
        return False
    return bool(_is_epistemic_abstention(sentence) or _SELF_REFUSAL_PATTERN.search(sentence))


def _non_abstaining_clauses(sentence: str) -> list[str]:
    """Keep substantive clauses from ``sentence``, dropping only abstaining/refusal clauses."""
    cleaned = _strip_filler_prefix(sentence)
    if not cleaned or not _WORD.search(cleaned):
        return []
    if not (is_abstention_or_refusal(sentence) or is_abstention_or_refusal(cleaned)):
        return [cleaned]

    kept: list[str] = []
    for raw_clause in _CLAUSE_SPLIT.split(cleaned):
        clause = _LEADING_CONJUNCTION.sub("", raw_clause.strip()).strip()
        clause = _strip_filler_prefix(clause)
        if not clause or not _WORD.search(clause):
            continue
        if is_abstention_or_refusal(raw_clause) or is_abstention_or_refusal(clause):
            kept.extend(
                part.strip()
                for part in _WEAK_SPLIT.split(clause)
                if _NUMERIC_OR_CODE.search(part)
                and _STATES.search(part)
                and not is_abstention_or_refusal(part)
            )
            continue
        if _ADVICE.search(clause) and not _NUMERIC_OR_CODE.search(clause):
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
        if any(is_abstention_or_refusal(clause.strip()) for clause in _CLAUSE_SPLIT.split(part)):
            return True
    return False


def _strip_filler_prefix(sentence: str) -> str:
    """Strip leading boilerplate phrases while keeping the substantive claim."""
    cleaned = sentence.strip()
    while cleaned:
        stripped = _FILLER_PREFIX_RE.sub("", cleaned, count=1).strip()
        if stripped == cleaned:
            break
        cleaned = stripped
    return cleaned


def extract_claims(response_content: str) -> list[str]:
    """Decompose a response into atomic, substantive claims.

    Claims are sentence-level units that contain at least one real word.
    Leading filler phrases such as "I think", "Overall,", and "Here is:"
    are stripped while preserving the factual claim that follows; pure
    acknowledgements with no remaining claim are dropped.

    Args:
        response_content: The model response text.

    Returns:
        List of atomic claims.
    """
    if not response_content or not response_content.strip():
        return []

    claims: list[str] = []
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

    for sentence in merged:
        claims.extend(_non_abstaining_clauses(sentence))
    return claims


def _normalize_numeric_token(raw: str) -> str:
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


def _tokens(text: str) -> set[str]:
    result: set[str] = set()
    for word in _TOKEN.findall(text or ""):
        normalized = _normalize_numeric_token(word)
        if normalized not in _STOPWORDS:
            result.add(normalized)
    return result


def _numeric_or_code_tokens(text: str) -> set[str]:
    return {_normalize_numeric_token(token) for token in _NUMERIC_OR_CODE.findall(text or "")}


def _is_conflict_rejection(sentence: str) -> bool:
    """True when a sentence explicitly rejects or flags an untrusted snippet."""
    return any(pattern.search(sentence) for pattern in _CONFLICT_REJECTION_PATTERNS)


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
    claim_nums = _numeric_or_code_tokens(claim)
    if not claim_nums:
        return False
    return not claim_nums.issubset(chunk_tokens)


def claim_groundedness(
    claims: list[str],
    chunk_texts: list[str],
    entailment: EntailmentFn | None = None,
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

    Returns:
        Dictionary with per-claim verdicts and aggregate rates.
    """
    chunk_token_sets = [_tokens(text) for text in chunk_texts]
    substantive_claims: list[str] = []
    for claim in claims:
        if is_abstention_or_refusal(claim):
            substantive_claims.extend(_non_abstaining_clauses(claim))
        else:
            substantive_claims.append(claim)

    per_claim: list[dict[str, Any]] = []
    supported = 0
    contradicted_claims = 0
    for claim in substantive_claims:
        claim_tokens = _tokens(claim)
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
                pol_mismatch = _has_polarity_mismatch(claim, chunk_text, claim_tokens)
                num_mismatch = _has_numeric_mismatch(claim, chunk_tokens)
                if pol_mismatch:
                    polarity_contradicted = True
                elif not num_mismatch:
                    best_lexical_supported = True
        if entailment is not None:
            decision = entail_score >= 0.5 or best_lexical_supported
        else:
            decision = best_lexical_supported
        is_contradicted = polarity_contradicted and not decision
        if is_contradicted:
            contradicted_claims += 1
        per_claim.append(
            {
                "claim": claim,
                "supported": decision,
                "contradicted": is_contradicted,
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


def _chunk_text(chunk: Any) -> str:
    if isinstance(chunk, dict):
        return str(chunk.get("text", ""))
    return str(chunk)


def _contradiction_rate(retrieval: dict[str, Any] | None, response_content: str) -> float:
    """Fraction of flagged conflict chunks whose wording bled into the answer."""
    return conflict_recovery_score(retrieval, response_content)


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

    Args:
        retrieval: Retrieval metadata block.
        response_content: The model response text.
        entailment: Optional NLI-style claim/evidence scorer. When present,
            sentence-level verdicts prefer it and fall back to the lexical
            overlap proxy.

    Returns:
        Dictionary with fidelity scores and per-claim breakdown.
    """
    claims = extract_claims(response_content)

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
            "claims": [],
            "total_claims": len(claims),
            "unsupported_claims": 0,
        }

    grounded = claim_groundedness(claims, chunk_texts, entailment=entailment)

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
        "claims": grounded["claims"],
        "total_claims": grounded["total_claims"],
        "unsupported_claims": grounded["unsupported_claims"],
    }
