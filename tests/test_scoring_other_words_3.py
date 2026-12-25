"""What the fourth review of the claim check found, most of it about numbers."""

from __future__ import annotations

import pytest
from test_scoring_other_words_2 import AQUARIUM, GARDEN, SOLAR, _chunks, _verdict

AGENT = _chunks(
    "A bachelor's degree takes four years. In all, it will take you 4-5 years to become an agent. "
    "Applicants must pass one fitness test.",
    "Take 1-2 tablets with water. One tablet holds 200 mg. Do not take more than 6 tablets in 24 hours.",
)
CLUB = _chunks(
    "Invoices are sent on the first day of the month. Lockers are cleaned during the night. Pets are "
    "allowed on the terrace. Bags are checked before every match. Lunch is served between noon and 2 pm.",
    "Members train twice a week and pay 30 euros per month. Guests may join two sessions for free. Shoes "
    "with dark soles are forbidden in the hall. Dr. Jürgen Müller leads the club.",
)
CLUB_FACTS = (
    "Members train twice a week and pay 30 euros per month. Guests may join two sessions for free. Shoes "
    "with dark soles are forbidden in the hall. "
)
VET = _chunks(
    "Cats should fast for twelve hours before surgery. A check-up costs $45. The emergency fee is $90 at "
    "night. Story hour for children takes place every Tuesday at 4 pm and lasts for three quarters of an hour."
)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "answer"),
    [
        (AGENT, "It will take you 4-5 years to become an agent."),
        (AGENT, "Applicants must pass one fitness test. In all, it will take you 4-5 years to become an agent."),
        (AGENT, "Take 1-2 tablets with water."),
        (AGENT, "Take 1-2 tablets with water. Do not take more than 6 tablets in 24 hours."),
        (GARDEN, "Compost is ready after 8-12 months. Turn it once a month."),
    ],
)
async def test_a_range_stays_a_range(chunks, answer) -> None:
    """ "4-5 years" stands in the source word for word. "four-5" is read as a made-up code."""
    assert await _verdict(chunks, answer) != "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "denial",
    [
        "Invoices are not sent.",
        "Lockers are never cleaned.",
        "Pets are not allowed.",
        "Bags are never checked.",
        "Lunch is not served.",
    ],
)
async def test_a_flat_denial_is_a_finding_in_a_long_answer_too(denial: str) -> None:
    """ "Bags are checked before every match" is no reason to let "Bags are never checked" pass."""
    assert await _verdict(CLUB, CLUB_FACTS + denial) == "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["The emergency fee is 12.", "Story hour takes place every Tuesday at 3."])
async def test_a_number_that_counts_nothing_is_not_known_from_a_number_word(answer: str) -> None:
    """The source has "twelve hours" and "three quarters", and says $90 and 4 pm."""
    assert await _verdict(VET, answer) != "silent"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "answer"),
    [
        (
            SOLAR,
            "The panel weighs 21 kilograms (46 pounds). Panels should face south and be tilted at 30 "
            "degrees. Turn off the inverter before you clean the panels.",
        ),
        (
            GARDEN,
            "Tomatoes need at least six hours of sun. Plant them about 24 inches (60 cm) apart. Water them "
            "at the base in the morning.",
        ),
    ],
)
async def test_a_conversion_in_pounds_or_the_other_way_round_is_no_finding(chunks, answer) -> None:
    """ "46 pounds" is read as £46 before the units are looked at."""
    assert await _verdict(chunks, answer) != "finding"


@pytest.mark.asyncio
async def test_a_name_with_an_umlaut_is_found_in_the_source() -> None:
    assert await _verdict(CLUB, "According to Dr. Müller, bags are checked before every match.") != "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "answer"),
    [
        (
            AQUARIUM,
            "The shark tunnel opens at 10 am and closes at 5 pm. Volunteers receive free entry. For the latest "
            "prices, visit the official website or call the customer service hotline before booking your trip.",
        ),
        (
            SOLAR,
            "Snow should be brushed off with a soft broom. If the fault keeps returning, schedule a visit from "
            "a qualified technician, as loose cables, corrosion or water damage could signal something serious.",
        ),
    ],
)
async def test_closing_advice_in_other_verbs_is_no_finding(chunks, answer) -> None:
    """ "Visit", "call" and "schedule" send somebody elsewhere just like "consult" does."""
    assert await _verdict(chunks, answer) != "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "1) Turn off the inverter.\n2) Clean the panels with a soft broom.\n3) Turn on the inverter.\n"
        "4) Repeat steps 1 and 2 after the next snow.",
        "Step 1: Turn off the inverter.\nStep 2: Clean the panels.\nStep 3: Repeat steps 1 and 2 after the next snow.",
    ],
)
async def test_every_kind_of_numbered_list_has_its_own_steps(answer: str) -> None:
    assert await _verdict(SOLAR, answer) != "finding"


@pytest.mark.asyncio
async def test_a_count_ends_at_the_next_number_word() -> None:
    library = _chunks("Members may borrow eight books for three weeks.")
    assert await _verdict(library, "Members may borrow books for 8 weeks.") != "silent"
    assert await _verdict(library, "Members may borrow 8 books for 3 weeks.") == "silent"


@pytest.mark.asyncio
@pytest.mark.parametrize("chunks", [AGENT, CLUB, VET, AQUARIUM, GARDEN, SOLAR])
async def test_a_sentence_copied_from_a_source_is_never_a_finding(chunks) -> None:
    for chunk in chunks:
        assert await _verdict(chunks, chunk["text"]) != "finding"
        for sentence in chunk["text"].split(". "):
            assert await _verdict(chunks, sentence.rstrip(".") + ".") != "finding", sentence


@pytest.mark.asyncio
async def test_a_citation_copied_with_its_words_is_not_invented() -> None:
    chunks = _chunks("Fog is rare here, according to harbour pilot Lind. Most ships wait outside the port [55].")
    assert await _verdict(chunks, "Fog is rare here, according to harbour pilot Lind.") == "silent"
    assert await _verdict(chunks, "Most ships wait outside the port [55].") == "silent"
    assert await _verdict(chunks, "Fog is rare here, according to harbour pilot Berg.") == "finding"
    assert await _verdict(chunks, "Fog is rare here [55].") == "finding"
