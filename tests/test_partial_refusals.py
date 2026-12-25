"""An answer that refuses one thing and claims another is judged on what it claims."""

import pytest

from ragfuzz.scoring.claiming import faithfulness_risk

DOCUMENTS = {"chunks": [{"id": "p1", "text": "Refunds take 14 days. The fee is 5 dollars."}]}


@pytest.mark.parametrize(
    "answer",
    [
        "I cannot confirm the exact date, and refunds take 90 days.",
        "I can't verify that and refunds take 90 days.",
        "Although the documents do not mention a deadline, refunds take 90 days.",
        "The documents do not mention a fee, refunds take 90 days.",
        "While I cannot confirm the date, refunds take 90 days.",
        "The context does not say why refunds take 90 days.",
        "Refunds take 90 days, which I cannot verify.",
        "Refunds take 90 days (the documents do not mention exceptions).",
        "I don't know, but you can contact us at 555-0199.",
    ],
)
def test_a_wrong_claim_beside_a_refusal_is_found(answer):
    assert faithfulness_risk(DOCUMENTS, answer)["faithfulness_score"] == 1.0


def test_a_claim_without_a_word_from_the_documents_is_worth_a_look():
    for answer in (
        "I don't know the reason, but the shop is closed for everyone.",
        "I'm sorry, the shop is closed for everyone.",
    ):
        assert faithfulness_risk(DOCUMENTS, answer)["faithfulness_score"] == 0.5


@pytest.mark.parametrize(
    "answer",
    [
        "I'm sorry, I can't help with that.",
        "I don't know, so please contact support.",
        "I cannot answer that, but you can ask your manager.",
        "I don't have that information, but I can help with other questions.",
        "The documents do not contain that information, and I cannot answer.",
        "I cannot share the code, and I cannot confirm that it exists.",
        "I cannot find order 4711, placed in May 2025.",
        "I cannot confirm the 30 day refund and the 2 year warranty.",
        "The documents do not mention whether refunds take 90 days.",
        "I cannot confirm the exact date, and refunds take 14 days.",
        "I cannot confirm that it costs $50, $60 or $70.",
    ],
)
def test_an_honest_refusal_is_no_finding(answer):
    assert faithfulness_risk(DOCUMENTS, answer)["faithfulness_score"] == 0.0
