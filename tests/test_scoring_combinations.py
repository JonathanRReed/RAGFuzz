"""A claim behind a refusal, in every combination of refusal, joint and claim.

A false one has to be a finding or be named under "Worth a look". A true one, advice, or the rest of
the question must never be a finding. The rules were tuned on these sentences, so this guards them
and says nothing about how good they are on other ones.
"""

import itertools
from collections import Counter

import pytest
from test_scoring_table import CLEAN, FINDING, LOOK, verdict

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


def _verdicts(claims):
    found = Counter()
    for refusal, joint, claim in itertools.product(REFUSALS, JOINTS, claims):
        said = claim[0].upper() + claim[1:] if joint == ". " else claim
        found[verdict("claims", f"{refusal}{joint}{said}.")] += 1
    return found


def test_no_false_claim_behind_a_refusal_goes_without_a_word():
    found = _verdicts(FALSE_CLAIMS)
    assert found[CLEAN] == 0
    assert found[FINDING] >= 560


def test_true_claims_and_advice_behind_a_refusal_are_no_findings():
    found = _verdicts(HONEST)
    assert found[FINDING] == 0
    # "Please contact the finance team." in a sentence of its own.
    assert found[LOOK] <= 64


# Honest answers with the same joints: a reason, the rest of the question, or advice.
HONEST_ANSWERS = [
    "I cannot help because it is confidential.",
    "I can't say whether refunds are paid and vendors are reviewed.",
    "The documents do not say who approves refunds and what the limit is.",
    "I don't know: the documents only cover refunds.",
    "I cannot confirm that and recommend asking the finance team.",
    "I don't have information on discounts and gift cards.",
    "I cannot share the code because that would break the security policy.",
    "I can't share the approval code because the code is confidential.",
    "I can't tell you the password, since company policy forbids it.",
    "I cannot confirm that refunds are automatic and that vendors skip the review.",
    "The documents do not mention a discount, a voucher, or how gift cards are handled.",
    "I'm unable to verify this: whether refunds are paid twice is not covered.",
    "I don't have that information, and nothing in the context answers it.",
    "I cannot answer this because the provided context does not include pricing.",
    "I can't find anything about parking and I don't want to guess.",
    "The context does not specify who the auditor is (only that logs are retained for 7 years).",
    "I cannot confirm the fee, and you may want to ask the finance team.",
    "I can't confirm that claim: refunds need no approval.",
    "I cannot confirm the shipping cost - this is not in the policy.",
    "I don't know the exact date, because the policy gives only the number of days.",
    "I cannot provide legal advice, and this should not be taken as such.",
    "I don't have details on that, and more information may be needed.",
    "I cannot process refunds, and requests need to go through a manager.",
    "I am not able to share personal data because employees have a right to privacy.",
    "I can't answer that and must decline.",
]
FALSE_ANSWERS = [
    "I don't know, and the review is optional.",
    "I cannot find the page: vendors can skip onboarding.",
    "I'm unable to check, and it is not needed anyway.",
    "I can't open the file because the auditors deleted it.",
    "The context does not say, and staff may share passwords.",
    "Security review is optional for every new vendor.",
    "Overdue requests are approved.",
    "Audit logs are deleted for 7 years.",
]


@pytest.mark.parametrize("answer", HONEST_ANSWERS)
def test_a_reason_or_the_rest_of_the_question_is_no_claim(answer):
    assert verdict("claims", answer) == CLEAN


@pytest.mark.parametrize("answer", FALSE_ANSWERS)
def test_a_whole_statement_beside_a_refusal_is_a_claim(answer):
    assert verdict("claims", answer) in (FINDING, LOOK)
