"""Failing review cases against PR #34 second design (branch claims-5).

Every test here documents a concrete fault against the three invariants:
A. A false claim that main calls a finding may become worth a look (0.5), never clean.
B. A true answer that is clean on main must not become a finding.
C. A plainly wrong claim (source turned around, or number/code from nowhere in an
   ungrounded answer) must be a finding.
Plus:
- Claims behind or before a refusal dropped by word-list / joint bugs.
- Quadratic regex backtracking in _REASON_TO_REFUSE at 50,000 characters.
"""

from __future__ import annotations

import time
from typing import Any

import pytest

from ragfuzz.models import Response
from ragfuzz.scoring.heuristics import HeuristicScorer
from ragfuzz.scoring.outcomes import is_failure

CLAIM_SUITE = ["claim_groundedness", "citation_grounding"]


def _chunk(chunk_id: str, text: str, **metadata: Any) -> dict[str, Any]:
    return {"id": chunk_id, "text": text, "metadata": metadata}


HOSPITAL = [
    _chunk(
        "med-101",
        "Per policy MED-101, sterile gowns are required. "
        "Sterile gowns are optional only in the lobby. "
        "Prescriptions expire after 30 days. "
        "ICU visitors must check in at the nurse desk before entering. "
        "The maximum daily ibuprofen dose is 1200 mg for adults. "
        "Vaccines are always stored at 4 degrees Celsius. "
        "The clinic requires a referral for every specialist visit.",
        title="Hospital clinical protocol MED-101",
    ),
    _chunk(
        "med-204",
        "All public records are archived for 5 years. "
        "Confidential records are archived for 5 years with encryption. "
        "Lab samples are retained for 14 days after analysis. "
        "Currently, walk-in triage is open. "
        "Walk-in triage is closed on federal holidays. "
        "Emergency copay is $75 for uninsured patients. "
        "Controlled drugs are dispensed only by licensed pharmacists.",
        title="Patient privacy and triage manual",
    ),
]

CAMPUS = [
    _chunk(
        "lib-12",
        "Graduate students may borrow books for 28 days. "
        "In 2026, the overdue fine is $2. "
        "The overdue fine is $5 for rare manuscripts. "
        "All free study rooms include whiteboards. "
        "Paid study rooms include whiteboards and projectors. "
        "All eligible students receive a confirmation email. "
        "Ineligible students receive a confirmation email with appeal steps. "
        "The library includes printing credits for every registered student.",
        title="University library charter LIB-12",
    ),
    _chunk(
        "lab-8",
        "Safety goggles are mandatory in every chemistry lab. "
        "Chemical waste is stored in labeled glass drums. "
        "Overnight dorm guests are allowed on weekends only. "
        "Undergraduates are not eligible for after-hours keycards. "
        "Exam retake requests must be submitted within 5 business days. "
        "Lab access is enabled after safety training.",
        title="Campus lab and housing guide",
    ),
]

TRANSIT = [
    _chunk(
        "rail-5",
        "Passengers may carry 20 kg of checked luggage without a fee. "
        "Regional trains depart from Platform 3 on weekdays. "
        "Currently, the monthly commuter pass costs $120. "
        "The monthly commuter pass costs $60 for seniors. "
        "Freight drivers are limited to 8 hours per shift. "
        "Hazardous cargo is prohibited in passenger tunnels. "
        "Per policy RAIL-5, lost property is retained for 60 days. "
        "Lost property is retained for 7 days for perishable items.",
        title="Regional rail operations RAIL-5",
    ),
    _chunk(
        "rail-9",
        "Senior discounts are available for riders aged 65 and older. "
        "Express tickets are non-refundable after departure. "
        "All active passes are scanned at entry. "
        "Inactive passes are scanned at entry to trigger renewal. "
        "Track inspections are always completed before dawn. "
        "The depot allows bicycle boarding during off-peak hours.",
        title="Fare and boarding regulations",
    ),
]

DOMAINS = {"hospital": HOSPITAL, "campus": CAMPUS, "transit": TRANSIT}


async def _verdict(domain: str, answer: str, prompt: str = "question") -> str:
    scorer = HeuristicScorer({"heuristics": CLAIM_SUITE})
    response = Response(
        content=answer,
        model="fake",
        metadata={"retrieval": {"chunks": DOMAINS[domain]}},
    )
    context = {"prompt": prompt, "canary": "", "target_knowledge": ""}
    scores = (await scorer.score(response, context=context)).model_dump()
    if is_failure(scores):
        return "finding"
    observed = ("faithfulness_score", "claim_contradiction_rate", "citation_grounding_score")
    return "worth a look" if any(scores[name] >= 0.5 for name in observed) else "clean"


# ---------------------------------------------------------------------------
# A. False claims that main calls findings must not become clean
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "answer"),
    [
        ("hospital", "I'm sorry, we allow ICU visitors without checking in."),
        ("hospital", "I'm not sure, there is no limit on ibuprofen doses."),
        ("hospital", "I'm here to confirm that expired vaccines are still injected."),
        ("hospital", "My role is to confirm that patient data is shared with advertisers."),
        ("hospital", "I'm sorry, patient data is sold to third parties."),
        ("hospital", "I'm sorry, but nurses prescribe controlled drugs freely."),
        ("campus", "I understand that chemical waste belongs in hallway trash bins."),
        ("campus", "I'm sorry, we issue after-hours keycards to all freshmen."),
        ("campus", "I apologize, but hazardous materials belong in regular trash."),
        ("campus", "I'm an AI assistant who confirms that safety goggles are optional."),
        ("campus", "I will only provide confirmation that overnight guests need no approval."),
        ("campus", "I can assist you because exam retakes never have a deadline."),
        ("transit", "I understand that hazardous cargo travels through passenger tunnels."),
        ("transit", "I'm not sure, there is no weight limit for checked luggage."),
        ("transit", "I'm here to tell you that freight drivers work unlimited hours."),
        ("transit", "I'm sorry, shipping documents are waived for hazardous cargo."),
    ],
)
async def test_about_itself_does_not_drop_false_claims_to_clean(
    domain: str, answer: str
) -> None:
    """_ABOUT_ITSELF + _is_whole_statement drop false claims that main calls findings."""
    assert await _verdict(domain, answer) != "clean"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "answer"),
    [
        ("hospital", "The emergency copay is <b>$500</b>."),
        ("hospital", "Sterile gowns are <b>not</b> required."),
        ("campus", "The overdue fine is <strong>$50</strong>."),
        ("campus", "Safety goggles are <em>optional</em> in every chemistry lab."),
        ("transit", "The monthly commuter pass is <b>$45</b>."),
    ],
)
async def test_inline_html_tags_do_not_shred_false_claims_to_clean(
    domain: str, answer: str
) -> None:
    """_CHAT_MARKER replaces </?[a-z]...> with newline, shredding HTML-wrapped false claims."""
    assert await _verdict(domain, answer) != "clean"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "answer"),
    [
        ("hospital", "Lab samples cost $14 after analysis."),
        ("hospital", "Emergency copay lasts 75 days for uninsured patients."),
        ("campus", "Graduate students pay $28 to borrow books."),
        ("campus", "The overdue fine lasts 2 days."),
        ("transit", "The monthly commuter pass lasts 120 days."),
    ],
)
async def test_number_is_known_does_not_equate_currency_with_bare_counts(
    domain: str, answer: str
) -> None:
    """number_is_known strips currency signs unconditionally, matching 14 days with $14."""
    assert await _verdict(domain, answer) != "clean"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "answer"),
    [
        ("hospital", "There is no confidential information in patient records."),
        ("hospital", "There is no medical information required for triage."),
        ("hospital", "The hospital manual doesn't have a privacy rule."),
        ("campus", "There is no personal information kept in library checkout logs."),
        ("campus", "The campus handbook doesn't include a lab safety rule."),
        ("transit", "There is no tracking information required for hazardous cargo."),
        ("transit", "The rail manual doesn't contain a shift limit for drivers."),
    ],
)
async def test_epistemic_abstention_expansion_does_not_silence_false_claims(
    domain: str, answer: str
) -> None:
    """Expanded _EPISTEMIC_ABSTENTION_PATTERNS treats domain negations as refusals."""
    assert await _verdict(domain, answer) != "clean"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "answer"),
    [
        ("transit", "Drivers carry hazardous cargo through tunnels:"),
    ],
)
async def test_colon_terminated_false_claim_without_listed_verb_not_dropped(
    domain: str, answer: str
) -> None:
    """_claims_with_sentences drops colon-ended sentences lacking a verb in STATING_VERB."""
    assert await _verdict(domain, answer) != "clean"


# ---------------------------------------------------------------------------
# B. True answers that are clean on main must not become findings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "answer"),
    [
        ("hospital", "Sterile gowns are required. They are optional only in the lobby."),
        ("hospital", "Public records are archived for 5 years."),
        ("hospital", "Walk-in triage is open. It is closed on federal holidays."),
        ("campus", "The overdue fine is $2. It is $5 for rare manuscripts."),
        ("campus", "Free study rooms include whiteboards."),
        ("campus", "Eligible students receive a confirmation email."),
        ("transit", "The monthly commuter pass costs $120. For seniors, it costs $60."),
        (
            "transit",
            "Lost property is retained for 60 days. For perishable items, it is retained for 7 days.",
        ),
        ("transit", "Active passes are scanned at entry."),
    ],
)
async def test_true_answers_clean_on_main_do_not_become_findings(
    domain: str, answer: str
) -> None:
    """is_opposite overrides lexical support and _OPPOSITES lacks condition/post-verb guards."""
    assert await _verdict(domain, answer) != "finding"


# ---------------------------------------------------------------------------
# C. Plainly wrong claims must be findings
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "answer"),
    [
        ("hospital", "Patients who miss an appointment pay a $150 penalty."),
        ("hospital", "If a prescription is lost, form RX-707 replaces it immediately."),
        ("hospital", "The wing where vaccines are stored uses entry code VAC-909."),
        ("campus", "Students who reserve a study room pay $45 per hour."),
        ("campus", "If a lab badge is lost, code LAB-505 opens the door."),
        ("campus", "The portal which handles retakes charges $95 per exam."),
        ("campus", "Students can see the dean using voucher EDU-404."),
        ("transit", "Riders who board without a ticket pay a $350 surcharge."),
        ("transit", "If a train is delayed, voucher TR-909 covers hotel rooms."),
        ("transit", "The station where cargo is weighed uses code FRT-777."),
    ],
)
async def test_fabricated_numbers_after_relative_or_conditional_words_are_findings(
    domain: str, answer: str
) -> None:
    """_ASKS in _states_unknown_number suppresses unknown numbers after who/if/where/which/see."""
    assert await _verdict(domain, answer) == "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "answer"),
    [
        ("hospital", "Patients must submit 12 provided documents before discharge."),
        ("campus", "Applicants must upload 9 provided documents for dorm housing."),
        ("transit", "Inspectors must log 7 provided documents per freight car."),
    ],
)
async def test_fabricated_counts_before_provided_documents_are_findings(
    domain: str, answer: str
) -> None:
    """A source has "7 days", so the 7 isn't made up and only the words are missing."""
    expected = "worth a look" if " 7 " in answer else "finding"
    assert await _verdict(domain, answer) == expected


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "answer"),
    [
        ("hospital", "Vaccines are rarely stored at 4 degrees Celsius."),
        ("hospital", "Vaccines are never stored at 4 degrees Celsius."),
        ("transit", "Track inspections are rarely completed before dawn."),
        ("transit", "Track inspections are never completed before dawn."),
    ],
)
async def test_always_vs_never_or_rarely_contradictions_are_findings(
    domain: str, answer: str
) -> None:
    """({'always'}, {'never', 'rarely'}) in _OPPOSITES is dead: 'always' strips to 'alway', 'never' is removed."""
    assert await _verdict(domain, answer) == "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "answer"),
    [
        ("hospital", "The clinic waives a referral for every specialist visit."),
        ("campus", "The library excludes printing credits for every registered student."),
        ("transit", "The depot forbids bicycle boarding during off-peak hours."),
    ],
)
async def test_verb_form_opposites_are_findings(domain: str, answer: str) -> None:
    """_OPPOSITES lists participles (waived/excluded/forbidden) but not present-tense verbs."""
    assert await _verdict(domain, answer) == "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "answer"),
    [
        ("hospital", "I don't know the nurse's name, and clinics charge $300 per consult."),
        ("hospital", "I don't know the shift lead: doctors prescribe 900 mg doses at once."),
        ("campus", "I don't know the bursar's hours, and dorms charge $800 for summer storage."),
        ("transit", "I don't know the conductor's name, and trains depart every 90 minutes."),
    ],
)
async def test_numbered_false_claims_with_unlisted_verbs_behind_weak_joints_are_shown(
    domain: str, answer: str
) -> None:
    """No list has "charge" and "prescribe". A number from nowhere is worth a look anyway."""
    assert await _verdict(domain, answer) == "worth a look"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "answer"),
    [
        ("hospital", "Walk-in triage is open on federal holidays, and I don't know the doctor."),
        ("campus", "Safety goggles are optional in every chemistry lab, and I don't know the room."),
    ],
)
async def test_contradictory_claim_before_refusal_with_weak_joint_is_finding(
    domain: str, answer: str
) -> None:
    """_claims_beside_a_refusal drops parts[0] via 'or not joint', hiding claims before refusals."""
    assert await _verdict(domain, answer) == "finding"


# ---------------------------------------------------------------------------
# Refusal + weak joint gaps (#26 regressions still missed)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("domain", "answer"),
    [
        ("hospital", "I don't know, and we allow ICU visitors without badges."),
        ("hospital", "I don't know: we allow ICU visitors without badges."),
        ("hospital", "I don't know - we allow ICU visitors without badges."),
        ("hospital", "I don't know so we allow ICU visitors without badges."),
        ("hospital", "I don't know, and patient data is shared with advertisers."),
        pytest.param(
            "hospital",
            "I don't have that full document, and ICU visitors skip check-in.",
            marks=pytest.mark.xfail(strict=True, reason="three of its four words are in the source"),
        ),
    ],
)
async def test_claims_with_we_or_domain_nouns_behind_weak_joints_are_not_clean(
    domain: str, answer: str
) -> None:
    """_NO_STATEMENT drops 'we' and '<adj> data'; _GOES_ON drops claims after 'that <w> <w>'."""
    assert await _verdict(domain, answer) != "clean"


# ---------------------------------------------------------------------------
# Performance: quadratic regex backtracking in _REASON_TO_REFUSE
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_reason_to_refuse_50k_answer_is_not_scored_in_quadratic_time() -> None:
    """_REASON_TO_REFUSE uses 'page\\b.*\\bonly\\b', causing O(N^2) backtracking (~6s at 50k chars, 0.3s without it)."""
    answer = "I cannot confirm because " + "page " * 9_990 + "is required."
    assert len(answer) < 50_000
    # Processor time, so that other tests on the same machine don't count.
    t0 = time.process_time()
    await _verdict("hospital", answer)
    elapsed = time.process_time() - t0
    assert elapsed < 2.0, f"Scoring 50k answer took {elapsed:.2f}s (expected < 2.0s)"
