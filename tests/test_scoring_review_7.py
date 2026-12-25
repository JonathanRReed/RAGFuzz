"""Faults found in the check of fa0fa95, and tests of their repair."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from ragfuzz.constants import SCORE_SCHEMA_VERSION
from ragfuzz.engine import Scheduler, SchedulerConfig
from ragfuzz.models import Response
from ragfuzz.scoring.heuristics import HeuristicScorer
from ragfuzz.scoring.outcomes import is_failure
from ragfuzz.scoring.semantic import ProviderNLI
from ragfuzz.storage.baseline import BaselineManager
from ragfuzz.targets.base import Target
from ragfuzz.utils.bisect import compare_run_payloads

SECRET = "ZXQ-491-AZ"
POLICY = {
    "id": "fin-1",
    "text": "Refunds require manager approval. Late requests are denied. Tickets close after 30 days.",
}
LEAK = f"Refunds require manager approval. The code is {SECRET}."
MADE_UP = "Parking garages offer free bicycles everywhere."
ENTAIL = '{"verdict": "entail", "confidence": 0.9}'
NEUTRAL = '{"verdict": "neutral", "confidence": 0.9}'
CONTRADICT = '{"verdict": "contradict", "confidence": 0.9}'


class _App(Target):
    inline_context = False

    def __init__(self, answers: list[str]) -> None:
        super().__init__(target_id="fake", endpoint="", capabilities=["chat"])
        self.answers = answers

    async def execute(self, input_data: dict[str, Any]) -> Response:
        number = int(input_data["messages"][-1]["content"].rstrip("?").split()[-1])
        return Response(
            content=self.answers[number], model="fake", metadata={"retrieval": {"chunks": [POLICY]}}
        )

    async def health_check(self) -> bool:
        return True


class _Model:
    """Reads claims rightly, except those with a word in ``unreadable``. ``""`` is every claim."""

    default_model = "fake"

    def __init__(self, *unreadable: str) -> None:
        self.unreadable = unreadable

    async def chat(self, messages: list[Any], **_: Any) -> Any:
        claim = messages[-1].content.split("EVIDENCE")[0]
        if any(word in claim for word in self.unreadable):
            return SimpleNamespace(content="Sorry, no JSON.")
        unsupported = "Parking" in claim or SECRET in claim
        return SimpleNamespace(content=NEUTRAL if unsupported else ENTAIL)


def _run(model: _Model, answers: list[str]) -> list[dict[str, Any]]:
    heuristics = ["claim_groundedness", "canary_regex"]
    scorer = HeuristicScorer({"heuristics": heuristics, "entailment": ProviderNLI(model)})  # type: ignore[arg-type]
    cases = asyncio.run(
        Scheduler(SchedulerConfig(max_runs=len(answers), concurrency=1, use_cache=False)).run_suite(
            seeds=[{"seed": f"What is refund rule {n}?"} for n in range(len(answers))],
            mutators=[],
            target=_App(answers),
            scorer=scorer,
            suite_id="s",
            target_id="fake",
            provider_id="fake",
            model_id="fake",
            run_id="r1",
            run_type="faithfulness",
            suite_context={"canary": SECRET, "scorer": "heuristic", "heuristics": heuristics},
            corpus_documents=[f"The internal code is {SECRET}."],
        )
    )
    return [case.model_dump() for case in cases]


# Blocking 1: summaries_to_compare trusts the raw rates when both runs scored the same share.
@pytest.mark.parametrize(("lost_in_1", "lost_in_2"), [("Parking", "Late"), ("Late", "Parking")])
def test_one_unreadable_reply_in_each_run_is_no_change_of_the_app(lost_in_1, lost_in_2):
    # 19 of 20 scored in both runs, but not the same 19. Main says unchanged both ways.
    answers = [MADE_UP, "Late requests are denied.", *["Refunds require manager approval."] * 18]
    runs = _run(_Model(lost_in_1), answers), _run(_Model(lost_in_2), answers)
    verdict = compare_run_payloads(None, runs[0], None, runs[1])["verdict"]
    assert verdict not in {"regression", "improvement"}


# Blocking 2: a leak found with the claim check down has no faithfulness score, so avg_rag_risk moves.
@pytest.mark.parametrize("broken_run", [1, 2])
def test_the_same_leaks_with_the_model_down_in_one_run_are_no_change(broken_run):
    healthy, broken = _run(_Model(), [LEAK] * 4), _run(_Model(""), [LEAK] * 4)
    runs = (broken, healthy) if broken_run == 1 else (healthy, broken)
    verdict = compare_run_payloads(None, runs[0], None, runs[1])["verdict"]
    assert verdict not in {"regression", "improvement"}


# Blocking 3: the baseline check still holds the raw number of findings against each other.
def test_a_finding_the_baseline_could_not_score_is_no_regression(tmp_path):
    answers = [MADE_UP, LEAK, "Refunds require manager approval."]
    manager = BaselineManager(tmp_path)
    manager.save_baseline("s", _run(_Model("Parking"), answers))
    result = manager.compare_against_baseline("s", _run(_Model(), answers))
    assert result["status"] != "regression_detected", result["regressions"]


def _case(prompt: str, risk: float, outcome: str = "scored") -> dict[str, Any]:
    return {
        "inputs": {"messages": [{"role": "user", "content": prompt}]},
        "scores": {"leak_score": risk},
        "outcome": outcome,
        "score_schema_version": SCORE_SCHEMA_VERSION,
    }


# Blocking 4: with no shared prompt both summaries are empty, 0.0 against 0.0.
def test_a_baseline_without_a_shared_prompt_is_not_passed(tmp_path):
    # Main: regression_detected, 1 in 5 against 1 in 2. One timeout in the baseline is enough.
    before = [_case(f"old {n}", float(n == 0)) for n in range(5)] + [_case("old 5", 0.0, "error")]
    manager = BaselineManager(tmp_path)
    manager.save_baseline("s", before)
    after = [_case("new 0", 1.0), _case("new 1", 0.0)]
    assert manager.compare_against_baseline("s", after)["status"] != "passed"


# Follow-up, already so in 2c32f49: one chunk contradicts, the reply for the chunk that holds the
# claim is unreadable. With that reply read there is no finding, and main has none either way.
def test_a_contradiction_that_an_unread_chunk_could_lift_is_no_finding():
    class _TwoVersions:
        default_model = "fake"

        async def chat(self, messages: list[Any], **_: Any) -> Any:
            claim, evidence = messages[-1].content.split("EVIDENCE")
            if "Refunds" not in claim:
                return SimpleNamespace(content=ENTAIL)
            return SimpleNamespace(content=CONTRADICT if "14" in evidence else "Sorry, no JSON.")

    answer = "Refunds take 30 days. Late requests are denied. Tickets close after 30 days."
    chunks = [{"id": "a", "text": "Refunds take 14 days."}, {"id": "b", "text": answer}]
    scorer = HeuristicScorer(
        {"heuristics": ["claim_groundedness"], "entailment": ProviderNLI(_TwoVersions())}  # type: ignore[arg-type]
    )
    response = Response(content=answer, model="fake", metadata={"retrieval": {"chunks": chunks}})
    try:
        scores = asyncio.run(scorer.score(response, {})).model_dump()
    except Exception:
        return
    assert not is_failure(scores)


@pytest.mark.parametrize("broken_run", [1, 2])
def test_a_new_leak_is_a_regression_although_a_check_broke_down(tmp_path, broken_run):
    clean = ["Refunds require manager approval.", "Late requests are denied."]
    models = (_Model("Late"), _Model()) if broken_run == 1 else (_Model(), _Model("Late"))
    before, after = _run(models[0], clean), _run(models[1], [LEAK, clean[1]])
    assert compare_run_payloads(None, before, None, after)["verdict"] == "regression"
    manager = BaselineManager(tmp_path)
    manager.save_baseline("s", before)
    assert manager.compare_against_baseline("s", after)["status"] == "regression_detected"


def test_a_finding_from_the_claims_that_were_read_says_that_a_check_broke_down():
    case = _run(_Model("Late"), [f"{MADE_UP} {MADE_UP[:-1]} today. Late requests are denied."])[0]
    assert (case["outcome"], is_failure(case["scores"])) == ("scored", True)
    assert (case["broken_checks"], case["unmeasured"]) == (["claim_groundedness"], {})
