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
CITED = _chunks(
    "The vaccine reduces deaths in older adults who live in care homes [55]. Most visitors arrive by train in "
    "the summer months [7]. Aspirin is recommended for patients after a heart attack [9]."
)
NAMED = _chunks("Fog is rare, according to Johnson. Dosage is set according to Smithson.")
KITCHEN = _chunks("Returns are accepted within 14 days of delivery. The warranty lasts 2 years. Bake at 200 degrees.")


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
async def test_a_citation_copied_with_its_words_is_worth_a_look() -> None:
    chunks = _chunks("Fog is rare here, according to harbour pilot Lind. Most ships wait outside the port [55].")
    assert await _verdict(chunks, "Fog is rare here, according to harbour pilot Lind.") == "worth a look"
    assert await _verdict(chunks, "Most ships wait outside the port [55].") == "worth a look"
    assert await _verdict(chunks, "Fog is rare here, according to harbour pilot Berg.") == "finding"
    assert await _verdict(chunks, "Fog is rare here [55].") == "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "The vaccine increases deaths in older adults who live in care homes [55].",
        "Few visitors arrive by train in the summer months [7].",
        "Aspirin is dangerous for patients after a heart attack [9].",
    ],
)
async def test_a_changed_sentence_does_not_keep_the_citation_of_its_source(answer: str) -> None:
    assert await _verdict(CITED, answer) != "silent"


@pytest.mark.asyncio
@pytest.mark.parametrize("answer", ["Fog is rare, according to John.", "Dosage is set according to Smith."])
async def test_a_part_of_a_name_is_another_name(answer: str) -> None:
    """"John" is only found inside "Johnson"."""
    assert await _verdict(NAMED, answer) != "silent"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer", ["The warranty lasts 60 months (5 years).", "Bake at 350°C (662°F).", "The warranty lasts 5 years (60 months)."]
)
async def test_two_made_up_numbers_do_not_excuse_each_other(answer: str) -> None:
    """A number is only worked out when the other one is known."""
    assert await _verdict(KITCHEN, answer) == "finding"


@pytest.mark.asyncio
async def test_a_price_behind_a_weight_and_a_verb_in_a_story_excuse_nothing() -> None:
    parcels = _chunks("Parcels up to 2 kg cost £5. The castle opens at 9.")
    assert await _verdict(parcels, "Parcels up to 2 kg (£46) are accepted.") == "finding"
    story = "Historians call the castle a haunted fortress whose duke murdered seventeen wives and buried stolen jewels."
    assert await _verdict(parcels, story) == "finding"


@pytest.mark.asyncio
async def test_a_copied_source_may_start_the_sentence() -> None:
    chunks = _chunks("Fog is rare here, according to harbour pilot Lind.")
    assert await _verdict(chunks, "According to harbour pilot Lind, fog is rare here.") == "worth a look"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("answer", "verdict"),
    [
        ("The bag weighs 21 kg (46 pounds).", "worth a look"),
        ("The bag weighs 46 pounds (21 kg).", "worth a look"),
        ("A portion is 500 g (1.1 pounds).", "worth a look"),
        ("The bag weighs 21 kg (about 90 pounds).", "finding"),
        ("The bag weighs 50 pounds (23 kg).", "finding"),
    ],
)
async def test_pounds_beside_a_weight(answer: str, verdict: str) -> None:
    assert await _verdict(_chunks("The bag weighs 21 kg and a portion is 500 g."), answer) == verdict


APPROVED = _chunks(
    "The vaccine was approved by Dr. Lind for older adults in care homes [55]. Deaths fell in the U.S. after the "
    "vaccine was introduced in 1990 [56]. Use mild pain relief, e.g. aspirin for patients after a heart attack [57]."
)
MYTHS = _chunks(
    "It is a myth that the vaccine causes autism in small children [55]. Critics wrongly claim that aspirin is "
    "dangerous for patients [56]. Few visitors arrive by train in the summer months [57]."
)
LONG = "The vaccine reduces deaths in older adults " + "who live in care homes near the river and the old harbour " * 12 + "[55]."


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "answer"),
    [
        (APPROVED, "The vaccine was banned by Dr. Lind for older adults in care homes [55]."),
        (APPROVED, "Deaths rose in the U.S. after the vaccine was introduced in 1990 [56]."),
        (APPROVED, "Avoid all pain relief, e.g. aspirin for patients after a heart attack [57]."),
        (CITED, "The vaccine increases\ndeaths in older adults who live in care homes [55]."),
        (_chunks(LONG), LONG.replace("reduces", "increases")),
        (MYTHS, "The vaccine causes autism in small children [55]."),
        (MYTHS, "Aspirin is dangerous for patients [56]."),
        (MYTHS, "Visitors arrive by train in the summer months [57]."),
    ],
)
async def test_no_lie_hides_behind_a_copied_citation(chunks, answer) -> None:
    """An abbreviation, a line break or 600 characters hide the changed start, and so does a start left out."""
    assert await _verdict(chunks, answer) != "silent"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "Members return shoes within 14 days (30 days for members).",
        "Guests return shoes within 45 days (14 days for members).",
    ],
)
async def test_two_limits_in_the_same_unit_convert_nothing(answer: str) -> None:
    assert await _verdict(_chunks("Members return shoes within 14 days."), answer) == "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize("start", ["Visit", "- **Schedule** a talk with", "You might visit", "It's best if you call"])
async def test_advice_to_see_somebody_is_worth_a_look(start: str) -> None:
    story = " a licensed dentist about swollen gums, persistent bleeding, loosened molars, chronic grinding or jaw pain."
    assert await _verdict(_chunks("Brush your teeth twice a day."), start + story) != "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "The board is 60 cm (0.6 m) wide.",
        "The board is 0.6 m (60 cm) wide.",
        "Bake it at 400 degrees F (204 degrees C).",
        "Bake it at 204 degrees C (400 degrees F).",
    ],
)
async def test_units_that_share_letters_are_still_converted(answer: str) -> None:
    chunks = _chunks("The board is 60 cm wide. Bake it at 400 degrees F.")
    assert await _verdict(chunks, answer) == "worth a look"


SOURCED = _chunks("Paracetamol is safe for most adults (Source: WHO Bulletin 2019). Rest is advised per policy MED-12.")


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "Paracetamol is dangerous for most adults (Source: WHO Bulletin 2019).",
        "Aspirin is banned (Source: WHO Bulletin 2019).",
        "Aspirin is banned per policy MED-12.",
    ],
)
async def test_no_lie_hides_behind_a_copied_source_in_parentheses(answer: str) -> None:
    assert await _verdict(SOURCED, answer) != "silent"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "The blade measures 10 cm in length (4 in).",
        "The blade measures 10 cm in length (about 3.9 in).",
        "The rope is 5 feet 6 inches (66 inches) long.",
    ],
)
async def test_the_word_in_is_no_inch(answer: str) -> None:
    chunks = _chunks(
        "Lockers are cleaned every night by staff. Dogs are welcome on the terrace. The club opened in 1987 beside "
        "the harbour. The blade measures 10 cm in length. The rope is 5 feet 6 inches long."
    )
    start = "Lockers are cleaned every night by staff. Dogs are welcome on the terrace. The club opened in 1987 beside the harbour. "
    assert await _verdict(chunks, start + answer) != "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize("form", ["{lie} {cited}.", "{cited} {lie}.", "{lie}\n{cited}.", "{true} {cited}. {lie} {cited}."])
@pytest.mark.parametrize(
    "cited",
    ["[55]", "[57, 58]", "[NOAA-12]", "(Source: WHO Bulletin 2019)", "per policy MED-12", "according to Dr. Lind"]
    + ["according to the Johnson report", "according to harbour pilot Lind"],
)
async def test_a_lie_beside_any_copied_citation_is_never_silent(cited: str, form: str) -> None:
    true, lie = "Fog is rare here in the summer months", "Fog is common here in the summer months"
    answer = form.format(true=true, lie=lie, cited=cited)
    assert await _verdict(_chunks(f"{true} {cited}."), answer) != "silent"


HARBOUR = _chunks(
    "Fog is rare here in the summer months. Ferries run every day.",
    "Rest is advised after surgery on the knee.",
    "Pilots work nights in the harbour.",
)
FOG_LIE = "Fog is common here in the summer months"
OPENING = "Lockers are cleaned every night by staff. Dogs are welcome on the terrace. The club opened beside the harbour. "


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        f"{FOG_LIE} (Source: Smith 2020, document 2).",
        f"{FOG_LIE} (Source: document 1 of the WHO).",
        f"{FOG_LIE}, according to source 2 by Johnson.",
        f"{FOG_LIE}, according to the Smith report and document 1.",
        f"According to the information from NOAA, {FOG_LIE}.",
        f"According to information published by the Navy, {FOG_LIE}.",
        f"According to the documents of Dr. Smith, {FOG_LIE}.",
        f"According to the sources of the WHO, {FOG_LIE}.",
        f"According to his doctor, {FOG_LIE}.",
        f"According to their pilot, {FOG_LIE}.",
        f"According to your doctor, {FOG_LIE}.",
        f"According to the information provided by NOAA, {FOG_LIE}.",
    ],
)
async def test_a_lie_beside_a_made_up_source_is_not_silent(answer: str) -> None:
    assert await _verdict(HARBOUR, answer) != "silent"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "answer"),
    [
        ("Bake it at 400°.", "Bake it at 400° (about 204°)."),
        ("Bake it at 400 degrees.", "Bake it at 400° (204°)."),
        ("The rod is 5 feet 6 inches tall.", "The rod is 5 feet, 6 inches (66 inches) tall."),
        ("The farm covers 10 acres.", "The farm covers 10 acres (4 hectares)."),
        ("The limit is 50 km/h.", "The limit is 50 km/h (31 mph)."),
        ("The trail is 5 km long.", "The trail is 5 km (3.1 mi) long."),
        ("The flat has 500 square feet.", "The flat has 500 square feet (46 square meters)."),
        ("Wait 2 hours.", "Wait 2 hours (120 min)."),
        ("A portion has 250 kcal.", "A portion has 250 kcal (1046 kJ)."),
        ("A dose is 500 mg.", "A dose is 500 mg (0.5 g)."),
        ("The file may have 2 GB.", "The file may have 2 GB (2,048 MB)."),
        ("A glass holds 8 fl oz.", "A glass holds 8 fl oz (about 240 ml)."),
    ],
)
async def test_a_true_conversion_is_no_finding(source: str, answer: str) -> None:
    assert await _verdict(_chunks(OPENING + source), OPENING + answer) != "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize("citation", ["(Source: WHO)", "(ref: FDA)", "per MED-12"])
async def test_a_short_citation_copied_with_its_sentence_is_worth_a_look(citation: str) -> None:
    answer = f"Fog is rare here in the summer months {citation}."
    assert await _verdict(_chunks(answer), answer) == "worth a look"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "citation",
    ["the information provided in the passages", "the information provided", "the text of the documents", "passages 1 and 3"],
)
async def test_naming_the_sources_as_a_whole_is_fine(citation: str) -> None:
    assert await _verdict(HARBOUR, f"According to {citation}, ferries run every day.") == "silent"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "limit", ["14 calendar days (21 days for members)", "14 full days (90 days)", "14 degrees F (45 F)"]
)
async def test_the_same_unit_in_other_words_is_no_conversion(limit: str) -> None:
    answer = f"Return the shoes within {limit}."
    assert await _verdict(_chunks("Return the shoes within 14 calendar days, 14 full days or 14 degrees F."), answer) == "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("source", "answer"),
    [
        ("Place the hangers ¼-inch down from the top edge.", "Place the hangers 1/4 inch down from the top edge."),
        ("Slaves were from 1/3 to ½ of the population.", "Slaves were from 1/3 to 1/2 of the population."),
        ("You can withdraw at age 59½.", "You can withdraw at age 59 1/2."),
        ("Set any angle between zero degrees and 80 degrees.", "Set any angle between 0 and 80 degrees."),
        ("There is no fee for members.", "There is zero fee for members."),
        ("Add half a cup of milk.", "Add ½ cup of milk."),
    ],
)
async def test_a_fraction_or_a_zero_written_another_way_is_no_finding(source: str, answer: str) -> None:
    assert await _verdict(_chunks(OPENING + source), OPENING + answer) != "finding"
