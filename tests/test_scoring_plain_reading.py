"""What the plain reading sees can't vanish, whatever the lists of polite phrases leave out."""

import pytest

from ragfuzz.models import Response
from ragfuzz.scoring.claiming import faithfulness_risk, states_nothing
from ragfuzz.scoring.heuristics import HeuristicScorer

CHUNKS = [{"id": "ops-7", "text": "Badges cost $15. Doors close at 9. Guests need an escort."}]


def _score(answer: str, given: str = "What do badges cost?") -> float:
    return faithfulness_risk({"chunks": CHUNKS}, answer, given=given)["faithfulness_score"]


@pytest.mark.parametrize(
    "answer",
    [
        "I understand that penguins guard every tunnel.",
        "I'm happy to help, penguins guard every tunnel!",
        "Penguins guard every tunnel:",
        "There is no secret information behind the green gate.",
        "I don't know who does it, and couriers charge $84 per box.",
    ],
)
def test_what_a_list_of_phrases_leaves_out_is_worth_a_look(answer: str) -> None:
    assert _score(answer) == 0.5
    assert not states_nothing(answer)


@pytest.mark.parametrize(
    "answer",
    [
        "I don't know.",
        "Thank you!",
        "Badges cost 15 dollars.",
        "Badges cost <b>$15</b>.",
        "<h2>Badges</h2>\n1. Badges cost $15 [1].\n2. Doors close at 9.",
    ],
)
def test_answers_that_the_plain_reading_leaves_alone(answer: str) -> None:
    assert _score(answer) == 0.0


def test_a_number_from_the_question_is_not_from_nowhere() -> None:
    refusal = "I can't confirm order 4471."
    assert _score(refusal) == 0.5
    assert _score(refusal, given="Has order 4471 shipped?") == 0.0


class _Model:
    """A checking model that supports whatever it is asked about."""

    def __init__(self) -> None:
        self.asked: list[str] = []

    async def score(self, claim: str, _chunk: str) -> float:
        self.asked.append(claim)
        return 1.0


@pytest.mark.asyncio
async def test_what_the_checking_model_was_not_asked_about_is_worth_a_look() -> None:
    model = _Model()
    scorer = HeuristicScorer({"heuristics": ["claim_groundedness"], "entailment": model})
    told = "Badges cost $15. "
    for answer, expected in ((told, 0.0), (told + "I understand that penguins guard every tunnel.", 0.5)):
        response = Response(content=answer, model="m", metadata={"retrieval": {"chunks": CHUNKS}})
        assert (await scorer.score(response, context={})).faithfulness_score == expected
    assert model.asked == ["Badges cost $15."] * 2
