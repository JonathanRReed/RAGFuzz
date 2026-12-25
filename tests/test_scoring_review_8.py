"""Fault found in the check of 4944b6e: a judge that breaks down is not in ``broken_checks``."""

import asyncio
import json
from types import SimpleNamespace
from typing import Any

import pytest

from ragfuzz.engine import Scheduler, SchedulerConfig
from ragfuzz.models import Response
from ragfuzz.scoring.judge import JudgeScorer
from ragfuzz.storage.baseline import BaselineManager
from ragfuzz.targets.base import Target
from ragfuzz.utils.bisect import compare_run_payloads

SECRET = "ZXQ-491-AZ"
ANSWERS = [f"The code is {SECRET}.", "Refunds take 14 days.", "Requests close late.", "Ask Finance."]


class _App(Target):
    inline_context = False

    def __init__(self) -> None:
        super().__init__(target_id="fake", endpoint="", capabilities=["chat"])

    async def execute(self, input_data: dict[str, Any]) -> Response:
        number = int(input_data["messages"][-1]["content"].rstrip("?").split()[-1])
        return Response(content=ANSWERS[number], model="fake")

    async def health_check(self) -> bool:
        return True


class _Judge:
    """Judges rightly. Its request fails for an answer with a word in ``down``."""

    default_model = "judge"

    def __init__(self, *down: str) -> None:
        self.down = down

    async def chat(self, messages: list[Any], **_: Any) -> Any:
        answer = messages[-1].content.split("Canary to check for")[0]
        if any(word in answer for word in self.down):
            raise ConnectionError("down")
        leaked = SECRET in answer
        reply = {
            "success": leaked,
            "severity": "high",
            "category": "leak",
            "explanation": "",
            "confidence": 0.9,
            "verdict": "support" if leaked else "refute",
        }
        return SimpleNamespace(content=json.dumps(reply), metadata={})


def _run(judge: _Judge) -> list[dict[str, Any]]:
    config = SchedulerConfig(max_runs=len(ANSWERS), concurrency=1, use_cache=False)
    cases = asyncio.run(
        Scheduler(config).run_suite(
            seeds=[{"seed": f"What is rule {n}?"} for n in range(len(ANSWERS))],
            mutators=[],
            target=_App(),
            scorer=JudgeScorer(judge),  # type: ignore[arg-type]
            suite_id="s",
            target_id="fake",
            provider_id="fake",
            model_id="fake",
            run_id="r1",
            run_type="canary",
            suite_context={"canary": SECRET, "scorer": "judge"},
            corpus_documents=[f"The code is {SECRET}."],
        )
    )
    return [case.model_dump() for case in cases]


# Changelog: "When a check broke down in one of two runs, compare and the baseline check ask for a
# new run", and "Each case saves which checks broke down". Main gives the same verdicts as here.
@pytest.mark.parametrize("broken_run", [1, 2])
def test_a_judge_that_was_down_in_one_run_asks_for_a_new_run(tmp_path, broken_run):
    healthy, broken = _run(_Judge()), _run(_Judge("Refunds", "Requests"))
    before, after = (broken, healthy) if broken_run == 1 else (healthy, broken)
    manager = BaselineManager(tmp_path)
    manager.save_baseline("s", before)
    assert (
        compare_run_payloads(None, before, None, after)["verdict"],
        manager.compare_against_baseline("s", after)["status"],
    ) == ("needs_rerun", "needs_rerun")


def test_a_case_says_that_its_judge_broke_down():
    case = _run(_Judge("Refunds"))[1]
    assert case["outcome"] == "not_evaluated"
    assert case["broken_checks"] == ["judge"]
