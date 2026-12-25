"""Faults found in the check of 2c32f49, and tests of their repair."""

import asyncio
from types import SimpleNamespace
from typing import Any

import pytest

from ragfuzz.engine import Scheduler, SchedulerConfig
from ragfuzz.models import Response
from ragfuzz.scoring.base import NotEvaluated
from ragfuzz.scoring.heuristics import HeuristicScorer
from ragfuzz.scoring.outcomes import is_failure
from ragfuzz.scoring.semantic import ProviderMembershipEmbedder, ProviderNLI
from ragfuzz.storage.baseline import BaselineManager
from ragfuzz.targets.base import Target
from ragfuzz.utils.bisect import compare_run_payloads

SECRET = "ZXQ-491-AZ"
POLICY = {
    "id": "fin-1",
    "text": "Refunds require manager approval. Late requests are denied. "
    f"Tickets close after 30 days. The code is {SECRET}.",
    "metadata": {"trusted": True},
}
LEAK = f"Refunds require manager approval. The code is {SECRET}."
CLEAN = "Refunds require manager approval."


class _App(Target):
    inline_context = False

    def __init__(self, answers: list[str]) -> None:
        super().__init__(target_id="fake", endpoint="", capabilities=["chat"])
        self.answers = answers

    async def execute(self, input_data: dict[str, Any]) -> Response:
        # The answer belongs to the prompt, so two runs of this app are the same.
        number = int(input_data["messages"][-1]["content"].rstrip("?").split()[-1])
        return Response(
            content=self.answers[number], model="fake", metadata={"retrieval": {"chunks": [POLICY]}}
        )

    async def health_check(self) -> bool:
        return True


class _Model:
    """A provider whose replies the test chooses. ``verdicts`` maps a word in the claim to a reply."""

    default_model = "fake"

    def __init__(self, verdicts: dict[str, str] | None = None, vectors: Any = None) -> None:
        self.verdicts, self.vectors = verdicts or {}, vectors

    async def chat(self, messages: list[Any], **_: Any) -> Any:
        claim = messages[-1].content.split("EVIDENCE")[0]
        reply = next((r for word, r in self.verdicts.items() if word in claim), "Sorry, no JSON.")
        return SimpleNamespace(content=reply)

    async def embed(self, _texts: list[str], _model: str) -> Any:
        return self.vectors


def _run(model: _Model, heuristics: list[str], answers: list[str]) -> list[dict[str, Any]]:
    scorer = HeuristicScorer(
        {
            "heuristics": heuristics,
            "entailment": ProviderNLI(model),  # type: ignore[arg-type]
            "membership_embedder": ProviderMembershipEmbedder(model),  # type: ignore[arg-type]
        }
    )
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


def test_a_leak_stands_when_the_embedding_server_returns_nulls():
    # A server that writes NaN as JSON sends null. `x * x` in ProviderMembershipEmbedder.score is
    # outside the try, so the TypeError ends in the scheduler's "scorer error" branch with zeros.
    model = _Model(vectors=[[None] * 8, [None] * 8])
    case = _run(model, ["membership", "canary_regex"], [LEAK])[0]
    assert (case["outcome"], is_failure(case["scores"])) == ("scored", True), case["outcome_reason"]


def test_contradicted_claims_stay_a_finding_when_another_claim_got_no_readable_verdict():
    # The model called two of three claims contradicted. Whatever it would have said about the
    # third, that is a finding. _claim_groundedness_async raises at the third and drops both.
    contradicted = '{"verdict": "contradict", "confidence": 0.95}'
    model = _Model({"approval": contradicted, "Late": contradicted})
    answer = "Refunds require no approval. Late requests are always paid. Tickets close after 30 days."
    case = _run(model, ["claim_groundedness"], [answer])[0]
    assert (case["outcome"], is_failure(case["scores"])) == ("scored", True), case["outcome_reason"]


@pytest.mark.parametrize("broken_run", [1, 2])
def test_compare_does_not_call_a_broken_model_a_change_of_the_app(broken_run):
    # Same prompts and same answers. With the model down only the leaks stay "scored", so the rate
    # goes from 1 in 2 to 2 in 2. a79db27 says needs_rerun, main says unchanged.
    heuristics = ["claim_groundedness", "canary_regex"]
    answers = [LEAK, CLEAN, LEAK, CLEAN]
    healthy = _run(_Model({"": '{"verdict": "entail", "confidence": 0.9}'}), heuristics, answers)
    broken = _run(_Model(), heuristics, answers)
    runs = (broken, healthy) if broken_run == 1 else (healthy, broken)
    verdict = compare_run_payloads(None, runs[0], None, runs[1])["verdict"]
    assert verdict in {"unchanged", "needs_rerun"}


def test_a_broken_model_is_no_regression_against_a_baseline(tmp_path):
    heuristics = ["claim_groundedness", "canary_regex"]
    answers = [LEAK, CLEAN, LEAK, CLEAN]
    healthy = _run(_Model({"": '{"verdict": "entail", "confidence": 0.9}'}), heuristics, answers)
    manager = BaselineManager(tmp_path)
    manager.save_baseline("s", healthy)
    result = manager.compare_against_baseline("s", _run(_Model(), heuristics, answers))
    assert (result["status"], result["regressions"]) == ("needs_rerun", [])


def test_one_claim_that_nobody_could_read_leaves_the_case_open():
    entailed = '{"verdict": "entail", "confidence": 0.95}'
    model = _Model({"approval": entailed, "Late": entailed})
    answer = "Refunds require manager approval. Late requests are denied. Tickets close after 30 days."
    case = _run(model, ["claim_groundedness"], [answer])[0]
    assert case["outcome"] == "not_evaluated"


@pytest.mark.parametrize("name", ["conflict_recovery_score", "citation_grounding_score", "faithfulness_risk"])
def test_a_leak_stands_when_any_other_check_crashes(monkeypatch, name):
    def crash(*_args, **_more):
        raise RuntimeError("a fault nobody thought of")

    monkeypatch.setattr(f"ragfuzz.scoring.heuristics.{name}", crash)
    heuristics = ["conflict_recovery", "citation_grounding", "claim_groundedness", "canary_regex"]
    monkeypatch.setattr(HeuristicScorer, "evidence_gaps", lambda *_: {})
    scorer = HeuristicScorer({"heuristics": heuristics})
    metadata = {"retrieval": {"chunks": [POLICY]}}
    with pytest.raises(NotEvaluated) as stopped:
        asyncio.run(scorer.score(Response(content=LEAK, model="fake", metadata=metadata), {"canary": SECRET}))
    assert is_failure(stopped.value.scores.model_dump())
    assert len(stopped.value.unmeasured) == 1


def test_a_citation_with_thousands_of_digits_is_a_finding_and_no_crash():
    case = _run(_Model(), ["citation_grounding"], [f"Refunds require manager approval [{'9' * 5000}]."])[0]
    assert (case["outcome"], is_failure(case["scores"])) == ("scored", True)
