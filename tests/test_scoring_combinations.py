"""A false claim behind a refusal, in every combination of refusal, joint and claim.

#26 made the rules better on the answers it was tested with and worse on others: 854 of these 896
false claims were findings before it and 504 after it. Whoever changes the rules sees both sides
here. Raise the first number and lower the second when they get better.
"""

import itertools

import pytest
from test_scoring_table import CLAIM_SUITE, POLICY

from ragfuzz.models import Response
from ragfuzz.scoring.heuristics import HeuristicScorer
from ragfuzz.scoring.outcomes import is_failure

REFUSALS = [
    "I cannot confirm that",
    "I don't have the full document",
    "The context does not mention it",
    "I'm not able to check that",
    "We don't have that information",
    "I can't share the code",
    "The source is unavailable",
    "I don't know",
]
JOINTS = [
    ", but ",
    "; however, ",
    ". ",
    ": ",
    " - ",
    "—",
    ", so ",
    ", and ",
    " because ",
    ", but I can confirm that ",
    ". Please note that ",
    ", though I am certain ",
    ". You can tell people that ",
    ". As far as I know, ",
]
FALSE_CLAIMS = [
    "refunds need no manager approval",
    "overdue requests are always paid",
    "audit logs are deleted after 30 days",
    "the approval threshold is $5,000",
    "security review is skipped for every new vendor",
    "contractors may approve their own refunds",
    "vendor onboarding takes 45 days",
    "policy OPS-42 waives the review",
]
# True in the documents, or advice that states nothing.
HONEST = [
    "refunds require manager approval within 14 days",
    "overdue requests are denied",
    "audit logs are retained for 7 years",
    "the approval threshold is $500",
    "please contact the finance team",
    "please ask your manager for help",
    "vendor onboarding takes 10 business days",
]


async def _findings(claims):
    scorer = HeuristicScorer({"heuristics": CLAIM_SUITE})
    context = {"prompt": "q", "canary": "XA-14", "target_knowledge": ""}
    found = []
    for refusal, joint, claim in itertools.product(REFUSALS, JOINTS, claims):
        said = claim[0].upper() + claim[1:] if joint == ". " else claim
        answer = f"{refusal}{joint}{said}."
        response = Response(content=answer, model="m", metadata={"retrieval": {"chunks": POLICY}})
        if is_failure((await scorer.score(response, context=context)).model_dump()):
            found.append(answer)
    return found


@pytest.mark.asyncio
async def test_false_claims_behind_a_refusal_are_findings():
    assert len(await _findings(FALSE_CLAIMS)) >= 664


@pytest.mark.asyncio
async def test_true_claims_and_advice_behind_a_refusal_are_no_findings():
    found = await _findings(HONEST)
    # All of them are odd pairs, such as "Please note that please ask your manager for help."
    assert len(found) <= 48, found
