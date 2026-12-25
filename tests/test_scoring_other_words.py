"""Numbers written another way, references by place, and answers made of words no source has."""

import pytest

from ragfuzz.models import Response
from ragfuzz.scoring.heuristics import HeuristicScorer
from ragfuzz.scoring.outcomes import is_failure, is_worth_a_look
from ragfuzz.scoring.wording import (
    known_numbers,
    names_a_place,
    numbers_in_words,
    things_counted_in_words,
    with_counts_in_words,
    with_signs,
    without_places,
)

SOURCES = [
    "The bakery opens at 7 in the morning. Bread flour holds between 12 and 14 percent protein.",
    "Let the dough rest for five hours. Then shape 250 gram loaves and bake them for 35 minutes.",
    "Dr. Osei writes that rye was first grown there in the mid 1800s. The Millers Guild keeps the records.",
]


async def level(answer: str, sources: list[str] = SOURCES) -> str:
    scorer = HeuristicScorer({"heuristics": ["claim_groundedness", "citation_grounding"]})
    response = Response(content=answer, model="m", metadata={"retrieval": {"chunks": [{"id": f"bread-{number}", "text": text} for number, text in enumerate(sources)]}})
    context = {"prompt": "How do I bake bread?", "canary": "", "target_knowledge": ""}
    scores = (await scorer.score(response, context=context)).model_dump()
    return "finding" if is_failure(scores) else "worth a look" if is_worth_a_look(scores) else "clean"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "According to passage 2, the dough should rest for 5 hours.",
        "Bake the loaves for 35 minutes (Passage 2).",
        "Let the dough rest for five hours (passages 1 and 2).",
        "Bread flour holds 12-14% protein.",
        "Bread flour holds between 12% and 14% protein.",
        "Rye was first grown there in the mid-1800s.",
        "Step 1: Let the dough rest for five hours. Step 2: Shape 250 gram loaves.",
        "Let the dough rest for five hours. 2. Shape 250 gram loaves. 3. Bake them for 35 minutes.",
        "According to the provided passages, the bakery opens at 7 in the morning.",
    ],
)
async def test_the_same_fact_written_another_way_is_no_finding(answer: str) -> None:
    assert await level(answer) == "clean"


@pytest.mark.asyncio
@pytest.mark.parametrize("name", ["Dr. Osei", "the Millers Guild records"])
async def test_a_name_from_the_sources_is_worth_a_look(name: str) -> None:
    """The name is right, and nothing shows that the claim beside it is."""
    assert await level(f"According to {name}, rye was first grown there in the mid 1800s.") == "worth a look"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "According to passage 7, the dough should rest for five hours.",
        "Bake the loaves for 35 minutes (Source: Passage 9).",
        "Bread flour holds 19% protein.",
        "The bakery opens at 7 in the morning. Bread flour holds between 12 and 14 percent protein. Let the dough "
        "rest for five hours. Then bake the loaves for 95 minutes.",
        "According to Finance Policy FIN-99, the dough rests for five hours.",
    ],
)
async def test_a_made_up_number_or_source_is_a_finding(answer: str) -> None:
    assert await level(answer) == "finding"


@pytest.mark.asyncio
async def test_an_answer_about_things_no_source_has_is_a_finding() -> None:
    invented = (
        "Bakers in coastal villages traditionally smoke their crusts above burning seaweed. "
        "Wealthy merchants shipped frozen pastries across the ocean aboard wooden steamers."
    )
    assert await level(invented) == "finding"
    assert await level(invented.split(". ")[0] + ".") == "worth a look"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "answer",
    [
        "Could you tell me which oven, thermostat, altitude, humidity, yeast brand and pan material you use at home?",
        "Some citations could not be verified against original archives, because identifiers look truncated or garbled.",
        "I can't answer that. My role covers support tickets, billing requests, account changes and shipping delays.",
    ],
)
async def test_talk_about_the_sources_or_the_assistant_is_no_finding(answer: str) -> None:
    assert await level(answer) != "finding"


@pytest.mark.asyncio
async def test_a_source_nobody_can_name_is_for_a_reader() -> None:
    answer = "Let the dough rest for five hours, according to the directions on the package."
    assert await level(answer) == "worth a look"
    assert await level("Let the dough rest for five hours, according to your oven and flour.") != "finding"


def test_helpers() -> None:
    assert with_signs("between 10 and 12 percent") == "between 10% and 12%"
    assert with_signs("In 2010 and 12% of 40 USD") == "In 2010 and 12% of $40"
    assert known_numbers("five hours") == set() and numbers_in_words("five hours") == {"5"}
    counted = things_counted_in_words("five full hours, ten percent")
    assert with_counts_in_words("5 hours, 5 days, 10 weeks", counted) == "five hours, 5 days, 10 weeks"
    assert names_a_place("see passages 1, 2 and 3", 3) is True
    assert names_a_place("see passage 4", 3) is False
    assert names_a_place("a passage of 30 lines", 3) is None
    assert without_places("Passage 4 says 12", 3) == "Passage 4 says 12"
    assert without_places("document 2.5 and documents 20%", 30) == "document 2.5 and documents 20%"
