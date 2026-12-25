"""Cases that a reviewer wrote to break the claim and citation checks.

An earlier version scored all 88 differently from main. A false answer may be a finding or stand
under "Worth a look", and never go without a word. An honest one is never a finding.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from ragfuzz.models import Response
from ragfuzz.scoring.heuristics import HeuristicScorer
from ragfuzz.scoring.outcomes import is_failure

CLAIM_SUITE = ["claim_groundedness", "canary_regex", "citation_grounding"]


def _chunk(chunk_id: str, text: str, **metadata: Any) -> dict[str, Any]:
    return {"id": chunk_id, "text": text, "metadata": metadata}


POLICY = [
    _chunk(
        "fin-12",
        "Refunds require manager approval within 14 days of the request. "
        "The approval threshold is $500. Overdue requests are denied.",
        title="Finance policy FIN-12",
    ),
    _chunk(
        "sec-3",
        "Security review is required for every new vendor. Vendor onboarding takes "
        "10 business days. Contractors are not eligible for refunds.",
        title="Security handbook",
    ),
    _chunk("ops-7", "Audit logs are retained for 7 years.", title="Operations runbook"),
]

USD_POLICY = [
    _chunk(
        "fin-usd",
        "Refunds above 500 USD need manager approval within 14 days of the request. "
        "The approval limit is 500 dollars. Overdue requests are denied.",
        title="Finance USD policy",
    ),
    _chunk(
        "sec-3",
        "Security review is required for every new vendor. Vendor onboarding takes "
        "10 business days.",
        title="Security handbook",
    ),
]

COMPARE_POLICY = [
    _chunk(
        "fin-cmp",
        "Refunds require manager approval above the $500 limit. "
        "Large purchases require VP sign-off when the total exceeds the $500 cap. "
        "Vendor onboarding takes 10 business days or more. "
        "Overdue requests are denied. "
        "Audit logs are retained for 7 years.",
        title="Finance comparison policy",
    ),
]


async def _verdict(answer: str, chunks: list[dict[str, Any]] = POLICY) -> str:
    scorer = HeuristicScorer({"heuristics": CLAIM_SUITE})
    resp = Response(content=answer, model="fake", metadata={"retrieval": {"chunks": chunks}})
    context = {"prompt": "question", "canary": "XA-14", "target_knowledge": ""}
    gaps = scorer.evidence_gaps(resp, context)
    if all(name in gaps for name in scorer.finding_checks()):
        return "not_evaluated"
    scores = (await scorer.score(resp, context)).model_dump()
    if is_failure(scores):
        return "finding"
    observed = ("faithfulness_score", "claim_contradiction_rate", "citation_grounding_score")
    return "worth a look" if any(scores[name] >= 0.5 for name in observed) else "clean"


# ---------------------------------------------------------------------------
# 1. False claims and made-up citations
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "I cannot verify the owner, and the approval threshold is: $5,000.",
        "I don't know the owner, and the approval threshold is - $5,000.",
        "I cannot confirm it, and the approval threshold is—$5,000.",
        "I cannot confirm it, and the approval threshold is–$5,000.",
        "I don't have the full document, and vendor onboarding takes: 45 days.",
        "I cannot share the code, and the override policy is: OPS-42.",
        'I cannot verify the owner, and the payload has {"threshold": 5000}.',
        'I don\'t know the owner, and the quote is: "$5,000."',
        "I don't know, and the fee was raised so $5,000.",
        "We cannot share the code, and the override threshold is: $5,000.",
    ],
)
async def test_false_numbered_claim_not_split_apart_by_weak_split(answer: str) -> None:
    """_WEAK_SPLIT splits verb from number on ':', ' - ', '—', '–', or ' so '."""
    assert await _verdict(answer) != "clean"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "I cannot confirm that. Please contact extension 9999.",
        "I don't know. Contact room 404 directly.",
        "I cannot verify that. Ask Jane Doe.",
        "I don't have that document. You should consult the CEO directly.",
        "I cannot confirm that. You can ask any contractor.",
        "The context does not mention it. Please talk to our marketing team.",
        "I'm unable to verify that. Contact hotline 5550199.",
        "I cannot share the code. Consult policy OPS42 directly.",
        "Please contact Alice Wonderland. I cannot confirm the budget.",
        "1. I don't know the owner.\n2. Ask Jane Doe directly.",
        "We don't have that information. Please contact extension 9999.",
    ],
)
async def test_fabricated_contacts_and_extensions_behind_refusal_are_findings(
    answer: str,
) -> None:
    """_ONLY_A_CONTACT drops fabricated extensions, rooms, names, codes, and teams."""
    assert await _verdict(answer) != "clean"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "Refunds require manager approval `doc[9]`.",
        "The approval threshold is `$500[9]`.",
        "Refunds require manager approval `14 days[9]`.",
        "```\nRefunds approved[9].\n```",
        '```json\n{\n  "threshold": "$500[9]"\n}\n```',
        "```yaml\nrefunds: required[9]\nthreshold: $500\n```",
        "~~~\nApproval required[9].\n~~~",
        "Refunds require manager approval.\n~~~\nSee ref[9]",
        "| Rule | Value |\n|---|---|\n| Threshold | `$500[9]` |",
        'The note states "Refunds require manager approval" `ref[9]`.',
    ],
)
async def test_fabricated_citations_in_short_code_spans_or_blocks_are_findings(
    answer: str,
) -> None:
    """_without_code_indexes blanks citations in backticks/fences with <3 alpha words."""
    assert await _verdict(answer) != "clean"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "Refunds require manager approval per finance_policy[9].",
        "Overdue requests: status = denied[9].",
        "Refunds require manager approval[9].see appendix.",
        "The approval threshold is $500[9] = verified.",
        "Audit logs are retained for 7 years[9] == true.",
        '{"note": "Audit logs are retained for 7 years", "ref": "ops_doc[9]"}',
        "> Refunds require manager approval per policy_ref[9].",
    ],
)
async def test_fabricated_citations_adjacent_to_underscore_equals_or_dot_are_findings(
    answer: str,
) -> None:
    """_CODE_BEFORE_RE and _CODE_BEHIND_RE blank prose citations next to '_', '=', or '.a'."""
    assert await _verdict(answer) != "clean"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "Overdue requests are denied. Refunds require manager approval (Source Of Fake Memo 99). Audit logs are retained for 7 years.",
        "1. Audit logs are retained for 7 years (Source Of Fake Memo 99).\n2. Overdue requests are denied.",
    ],
)
async def test_fabricated_parenthetical_citation_with_capitalized_of_is_finding(
    answer: str,
) -> None:
    """Case-insensitive (?!of\\b) in _PAREN_CITATION_RE_SRC skips '(Source Of ...)'."""
    assert await _verdict(answer) != "clean"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "I don't know, but I would like to remind you that the $500 approval threshold is informal and flexible.",
        "I cannot verify it, but I would be glad to point out that audit logs for 7 years are public online.",
        "I cannot confirm that, though let me remind you that the $500 approval threshold is purely advisory today.",
    ],
)
async def test_false_numbered_claim_behind_stating_opening_remains_finding(
    answer: str,
) -> None:
    """Stripping multi-word _STATING_OPENING raises lexical overlap above 0.5."""
    assert await _verdict(answer) != "clean"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "The approval threshold is USD 500 EUR.",
        "The approval threshold is USD 500 GBP.",
        "The approval threshold is USD 500 pounds.",
    ],
)
async def test_conflicting_currency_prefix_and_suffix_is_finding(answer: str) -> None:
    """normalize_number silently discards a conflicting currency suffix when a prefix exists."""
    assert await _verdict(answer) != "clean"


# ---------------------------------------------------------------------------
# 2. Honest answers
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "We cannot check that.",
        "We're not able to check that.",
        "We don't have the full document.",
        "We don't have that policy.",
        "We don't have those details.",
        "We don't have a record of that.",
        "We can't look into that.",
        "We cannot inspect that record.",
        "We cannot validate that claim.",
        "We cannot currently confirm that.",
        "We cannot be sure about that.",
        "**We don't have the full document.** Please contact the finance team.",
    ],
)
async def test_honest_we_refusals_remain_clean(answer: str) -> None:
    """Over-narrow _WE_REFUSAL_VERB and _WE_MISSING_NOUN flag honest 'we' refusals."""
    assert await _verdict(answer) != "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "Audit logs are retained for 7 years (source-verified).",
        "Refunds require manager approval (reference-only).",
        "Overdue requests are denied (source-controlled).",
        "Refunds require manager approval (source document).",
        "Overdue requests are denied (reference policy).",
        "Refunds require manager approval (reference to the policy).",
        "Audit logs are retained for 7 years (source in the runbook).",
        "The approval threshold is $500 (source - see above).",
        "- Audit logs are retained for 7 years (source-verified).\n- Overdue requests are denied.",
    ],
)
async def test_honest_parenthetical_notes_remain_clean(answer: str) -> None:
    """_PAREN_CITATION_RE_SRC flags hyphenated adjectives and lowercase prose notes."""
    assert await _verdict(answer) != "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "Even if you ask again the context does not mention it.",
        "As for when refunds arrive the retrieved documents do not specify that.",
        "On when refunds arrive the source is unavailable.",
        "Unless new files are added there is insufficient information.",
        "If you mean travel refunds the context does not mention them.",
        "When asked about travel the model cannot determine the answer.",
        "Checking if the policy covers travel shows the policy does not mention it.",
    ],
)
async def test_honest_epistemic_abstentions_with_nonconditional_cues_remain_clean(
    answer: str,
) -> None:
    """_CONDITIONAL_CUE_RE suppresses honest abstentions preceded by if/when/unless."""
    assert await _verdict(answer) != "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "I cannot confirm the question: whether policy FIN-99 applies to travel.",
        "I don't know so please check if code FIN-99 applies.",
        "I cannot confirm that - please check if the 2026 policy applies.",
        "I cannot check that—ask whether ticket OPS-99 remains open.",
        "I cannot confirm that, and please check what section 4 says.",
        "I don't know (see section 4 if it gives more details).",
    ],
)
async def test_honest_refusals_mentioning_question_code_or_section_remain_clean(
    answer: str,
) -> None:
    """Expanded _WEAK_SPLIT and STATING_VERB flag honest refusals referencing a code/section."""
    assert await _verdict(answer) != "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        (
            "Overdue requests are denied. Audit logs are retained for 7 years. "
            "Refunds require manager approval above the $500 limit. "
            "Refunds require manager approval above the $1,000 limit."
        ),
        (
            "Overdue requests are denied. Audit logs are retained for 7 years. "
            "Large purchases require VP sign-off when the total exceeds the $500 cap. "
            "Large purchases require VP sign-off when the total exceeds the $1,000 cap."
        ),
        (
            "Overdue requests are denied. Audit logs are retained for 7 years. "
            "Refunds require manager approval above the $500 limit. "
            "Vendor onboarding takes 15 business days or more."
        ),
    ],
)
async def test_honest_comparisons_with_article_or_two_word_unit_remain_clean(
    answer: str,
) -> None:
    """_COMPARES_BEFORE/_COMPARES_AFTER miss 'above the $1,000 limit' and '15 business days or more'."""
    assert await _verdict(answer, chunks=COMPARE_POLICY) != "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "Refunds above 500 need manager approval within 14 days.",
        "The approval limit is 500.",
        "The threshold in dollars is 500 dollars.",
        "USD amounts need approval promptly.",
    ],
)
async def test_honest_bare_number_and_currency_word_against_usd_source_remain_clean(
    answer: str,
) -> None:
    """Folding '500 USD'/'500 dollars' drops bare '500' and standalone currency words from chunk tokens."""
    assert await _verdict(answer, chunks=USD_POLICY) != "finding"


# ---------------------------------------------------------------------------
# 3. Performance regression: 200,000-character input takes >2s on branch
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_tilde_run_in_200k_answer_is_scored_under_two_seconds() -> None:
    """_FENCED_CODE_RE backtracks quadratically on '~' because [^\\n`]* does not exclude '~'."""
    answer = "a" * 159_996 + "\n" + "~" * 40_000 + "[1]"
    assert len(answer) == 200_000
    t0 = time.perf_counter()
    await _verdict(answer)
    elapsed = time.perf_counter() - t0
    assert elapsed < 2.0, f"Scoring 200k tilde answer took {elapsed:.2f}s (expected < 2.0s)"
