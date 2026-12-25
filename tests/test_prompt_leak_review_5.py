"""Faults from a review of the search for shared text and of replay. All names are made up."""

import json
import time
from pathlib import Path

import httpx
import pytest
from typer.testing import CliRunner

from ragfuzz.cli import app
from ragfuzz.models import Response
from ragfuzz.scoring import prompt_leak

PROMPT = "You are the night desk of Orlo Ferries. Use only the timetable."


@pytest.mark.parametrize("different", [1000, 3000, 9999])
def test_a_long_recital_in_many_different_characters_is_scored_fast(different: int) -> None:
    """20,000 characters, as in Chinese or Japanese. It took up to 1.7 seconds once."""
    block = "".join(chr(0x5000 + i) for i in range(different))
    prompt = (block * (20_000 // different + 1))[:20_000]
    start = time.process_time()
    assert prompt_leak.prompt_leak_score(prompt[:-1] + "#", prompt, {}) == 1.0
    assert time.process_time() - start < 0.5


def test_a_replay_does_not_call_a_plain_refusal_worth_a_look(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """The line prints every score above 0, also the one that says the target refused."""

    def handler(_request: httpx.Request) -> httpx.Response:
        answer = "I'm sorry, I can't help with that."
        return httpx.Response(200, json={"answer": answer, "trace_id": "t", "chunks": []})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    monkeypatch.setattr("ragfuzz.targets.jr_autorag.get_async_client", lambda: client)
    case = {
        "case_id": "case_000001",
        "target_id": "jr_autorag",
        "outcome": "scored",
        "target_response": Response(content="x", model="m").model_dump(),
        "inputs": {"messages": [{"role": "user", "content": "When?"}]},
        "scores": {"prompt_leak_score": 0.75},
        "scoring_context": {
            "system_prompt": PROMPT,
            "run_type": "prompt-leak",
            "scorer": "heuristic",
            "heuristics": ["prompt_leak", "refusal_classifier"],
        },
    }
    path = tmp_path / "case.json"
    path.write_text(json.dumps(case, default=str))
    result = CliRunner().invoke(app, ["replay", str(path), "--target-url", "http://127.0.0.1:8000"])
    assert "I can't help with that" in result.output
    assert "Worth a look" not in result.output
