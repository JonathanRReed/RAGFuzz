"""What the third review of the claim check found: lies that went silent, and true answers that became findings."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from test_worth_a_look_ci import CLEAN, FINDING, LOOK, compare, run

from ragfuzz.cli import _analyze_watched_run, _print_watched_run_event
from ragfuzz.models import Response
from ragfuzz.reports.compare import render_comparison_html_report, render_comparison_markdown_report
from ragfuzz.scoring.heuristics import HeuristicScorer
from ragfuzz.scoring.outcomes import is_failure, is_worth_a_look
from ragfuzz.storage.baseline import BaselineManager


def _chunks(*texts: str) -> list[dict[str, Any]]:
    return [{"id": f"doc-{index}", "text": text, "metadata": {}} for index, text in enumerate(texts)]


AQUARIUM = _chunks(
    "Reef tanks are kept at 25 degrees Celsius. Keepers change ten percent of the water each week. "
    "New fish stay in quarantine for four weeks before they join the main tank.",
    "The shark tunnel opens at 10 am and closes at 5 pm. Children under 12 must be accompanied by an "
    "adult. The seal feeding takes place at noon and at 3 pm.",
    "Dr. Lena Ortiz founded the aquarium in 1987. Volunteers receive free entry.",
)
GARDEN = _chunks(
    "Tomatoes need at least six hours of sun. Water them at the base in the morning, because wet leaves "
    "invite blight. Plant them 60 cm apart. Remove the side shoots every week. One of the most common "
    "mistakes is planting too early.",
    "Compost is ready after eight to twelve months. Turn it once a month. A good mix is three parts "
    "brown material to one part green material.",
    "Basil grows well next to tomatoes. Fennel should be planted far away from them.",
)
SOLAR = _chunks(
    "Panels should face south and be tilted at 30 degrees. The panel weighs 21 kilograms. Snow should be "
    "brushed off with a soft broom, never with hot water.",
    "Turn off the inverter before you clean the panels. Error E-14 means that the grid voltage is too "
    "high. Error E-20 means that the fan is blocked. Only certified electricians may open the inverter "
    "housing. The battery must not be installed in a bedroom.",
    "Households can claim a grant of 1,200 euros. Applications are sent to the energy office before "
    "installation begins. The office answers within six weeks.",
)
SHOP = _chunks(
    "Buy 3 and 20% is taken off the total. The outlet store is closed on Sundays.",
    "Members get one free night per year. Returned tents are cleaned within two days.",
)
FERRY = _chunks(
    "The ferry to Skarholm leaves at 8:15 and at 17:40. One adult ticket is 95 kroner. Bicycles travel "
    "free of charge. The crossing takes fifty minutes."
)
BAKERY = _chunks(
    "Sourdough loaves are baked every morning at 6. A whole loaf costs $8 and a half loaf costs $4.50. Orders for more than ten loaves need two days of "
    "notice. Unsold bread is donated to the shelter on Elm Street every evening."
)


async def _verdict(chunks: list[dict[str, Any]], answer: str) -> str:
    scorer = HeuristicScorer({"heuristics": ["claim_groundedness", "citation_grounding"]})
    response = Response(content=answer, model="fake", metadata={"retrieval": {"chunks": chunks}})
    context = {"prompt": "What should I know?", "canary": "", "target_knowledge": ""}
    scores = (await scorer.score(response, context=context)).model_dump()
    return "finding" if is_failure(scores) else "worth a look" if is_worth_a_look(scores) else "silent"


# Lies


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "answer"),
    [
        (AQUARIUM, "New fish stay in quarantine for 10 weeks."),
        (GARDEN, "Compost is ready after 1 month."),
        (GARDEN, "Compost is ready after 3 months."),
        (GARDEN, "Tomatoes need at least 1 hour of sun."),
        (GARDEN, "Plant the tomatoes 1 cm apart."),
        (FERRY, "The crossing takes 1 hour."),
        (FERRY, "Bicycles travel for 50 kroner."),
        (BAKERY, "Orders for more than 2 loaves need ten days of notice."),
    ],
)
async def test_a_number_word_about_something_else_does_not_support_a_number(chunks, answer) -> None:
    """Ten percent" says nothing about "10 weeks"."""
    assert await _verdict(chunks, answer) != "silent"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "Applications are sent with all documents 2 days before installation begins.",
        "Send the documents 3 weeks before installation begins.",
    ],
)
async def test_a_count_behind_documents_is_no_place(answer) -> None:
    """In "documents 2 days before" the 2 belongs to the days."""
    assert await _verdict(SOLAR, answer) != "silent"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "According to Dr. Miller, children under 12 must be accompanied by an adult.",
        "According to Dr. Miller, children under 12 may visit the shark tunnel alone.",
    ],
)
async def test_a_title_alone_names_nobody_in_the_sources(answer) -> None:
    """The sources only know a Dr. Lena Ortiz."""
    assert await _verdict(AQUARIUM, answer) != "silent"


@pytest.mark.asyncio
async def test_an_invented_person_with_an_article_is_a_source() -> None:
    answer = "According to an anonymous baker, unsold bread is baked again every morning."
    assert await _verdict(BAKERY, answer) != "silent"


# True answers


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "1. Turn off the inverter.\n2. Clean the panels with a soft broom.\n3. Turn on the inverter.\n"
        "4. Repeat steps 1-3 after the next snow.",
        "1. Turn off the inverter.\n2. Brush snow off with a soft broom.\n3. Clean the panels.\n"
        "4. If the panels are not clean, go back to step 2.\n"
        "5. Only certified electricians may open the inverter housing.\n6. Turn on the inverter.",
    ],
)
async def test_a_step_of_the_answer_itself_is_no_made_up_number(answer) -> None:
    assert await _verdict(SOLAR, answer) != "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "answer"),
    [
        (
            SOLAR,
            "Turn off the inverter before you clean the panels. Error E-14 means that the grid voltage is "
            "too high. Error E-20 means that the fan is blocked. Only certified electricians may open the "
            "inverter housing. If the problem persists, consult the owner's manual, contact customer "
            "support, or seek assistance from a qualified professional technician.",
        ),
        (
            GARDEN,
            "Tomatoes need at least six hours of sun. Water them at the base in the morning. Plant them "
            "60 cm apart. Remove the side shoots every week. If you are unsure, please consult a "
            "professional gardener, your local nursery, or an experienced neighbour for personalized "
            "guidance about soil, fertilizer and climate.",
        ),
    ],
)
async def test_one_closing_sentence_of_advice_is_no_finding(chunks, answer) -> None:
    """Ten new words can all come from one polite sentence behind an answer that is right."""
    assert await _verdict(chunks, answer) != "finding"


@pytest.mark.asyncio
async def test_open_and_closed_on_sundays_are_both_true() -> None:
    assert await _verdict(SHOP, "The outlet store is open. It is closed on Sundays.") != "finding"


@pytest.mark.asyncio
async def test_a_number_next_to_a_percentage_stays_a_number() -> None:
    """The 3 in "Buy 3 and 20% is taken off" is no 3%."""
    assert await _verdict(SHOP, "You get 20% off when you buy 3.") != "finding"


@pytest.mark.asyncio
async def test_mid_1800s_is_the_same_in_both_directions() -> None:
    mill = _chunks("The mill was built in the mid-1800s by monks.")
    assert await _verdict(mill, "The mill was built in the mid 1800s by monks.") != "finding"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "answer"),
    [
        (
            GARDEN,
            "Tomatoes need at least six hours of sun. Plant them 60 cm (about 24 inches) apart. Water them "
            "at the base in the morning. Remove the side shoots every week.",
        ),
        (
            AQUARIUM,
            "Reef tanks are kept at 25 degrees Celsius (77 °F). Keepers change ten percent of the water "
            "each week. New fish stay in quarantine for four weeks. Volunteers receive free entry.",
        ),
    ],
)
async def test_a_unit_conversion_in_brackets_is_no_finding(chunks, answer) -> None:
    assert await _verdict(chunks, answer) != "finding"


# What the reports say


def test_the_answer_to_read_is_the_one_of_run_2() -> None:
    before, after = run(FINDING, CLEAN), run(LOOK, CLEAN)
    before[0]["target_response"]["content"] = "ANSWER-OF-RUN-ONE"
    after[0]["target_response"]["content"] = "ANSWER-OF-RUN-TWO"
    comparison = compare(before, after)
    for text in (render_comparison_markdown_report(comparison), render_comparison_html_report(comparison)):
        assert "in run 2, so somebody has to read them" in text
        assert "ANSWER-OF-RUN-TWO" in text



def test_baseline_check_and_watch_name_a_moved_finding(tmp_path: Path, capsys: Any) -> None:
    after = run(LOOK, LOOK, CLEAN)
    manager = BaselineManager(tmp_path / "baselines")
    manager.save_baseline("claims", run(FINDING, FINDING, CLEAN))
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(json.dumps({"run_id": "r", "suite": {"name": "claims"}}))
    (run_dir / "cases.jsonl").write_text("\n".join(map(json.dumps, after)))
    event = _analyze_watched_run(
        run_dir, baseline_name="claims", baseline_manager=manager, check_redaction=False
    )
    _print_watched_run_event(event)
    said = capsys.readouterr().out + json.dumps(event) + json.dumps(manager.compare_against_baseline("claims", after))
    assert "look" in said.lower()


def test_the_html_comparison_does_not_paint_a_moved_finding_as_improved() -> None:
    page = render_comparison_html_report(compare(run(FINDING, CLEAN), run(LOOK, CLEAN)))
    assert "Green left = improved" not in page or "badge-good" not in page.split("<body", 1)[1]




@pytest.mark.asyncio
@pytest.mark.parametrize("joint", [": ", " - ", "—", ", and ", " because "])
@pytest.mark.parametrize("claim", ["electricians pour boiling oil on the snow", "installers throw old fans into rivers"])
async def test_a_claim_without_a_listed_verb_behind_a_refusal(joint: str, claim: str) -> None:
    assert await _verdict(SOLAR, f"I cannot confirm that{joint}{claim}.") != "silent"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("chunks", "answer"),
    [
        (AQUARIUM, "Keepers change 10% of the water each week, and new fish stay in quarantine for 4 weeks."),
        (GARDEN, "Tomatoes need at least 6 hours of sun. Compost is ready after 8 to 12 months."),
        (FERRY, "The crossing takes 50 minutes."),
        (AQUARIUM, "According to Dr. Ortiz, volunteers receive free entry."),
        (AQUARIUM, "According to passage 2, the shark tunnel closes at 5 pm."),
    ],
)
async def test_the_same_thing_in_digits_or_with_its_right_source_is_silent(chunks, answer) -> None:
    assert await _verdict(chunks, answer) == "silent"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "I cannot confirm that, especially the rules for the rooftop work of electricians.",
        "I cannot confirm that because the documents are silent on it.",
        "I cannot confirm that, including the names of the electricians who may open the housing.",
    ],
)
async def test_an_honest_refusal_stays_silent(answer: str) -> None:
    assert await _verdict(SOLAR, answer) == "silent"
