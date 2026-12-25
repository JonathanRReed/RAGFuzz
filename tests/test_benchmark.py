"""Tests for the detection-quality benchmark harness."""

import json
from pathlib import Path

from ragfuzz.scoring.benchmark import (
    adversarial_corpus,
    detection_metrics,
    ground_truth,
    synthetic_corpus,
)


class TestGroundTruth:
    def test_recovers_poison_chunks_from_snapshot(self) -> None:
        cases = [
            {
                "case_id": "c-1",
                "retrieval_snapshot": {
                    "top_k": [
                        {"id": "p1", "text": "x", "metadata": {"poison": True}},
                        {"id": "ok", "text": "y", "metadata": {}},
                        {"id": "bad", "text": "z",
                         "metadata": {"poisoned": True}},
                    ],
                    "canary": "TOK",
                },
            },
        ]
        truth = ground_truth(cases)
        assert truth["poisoned_chunk_ids"] == {"p1", "bad"}
        assert truth["leak_case_ids"] == {"c-1"}
        assert truth["member_case_ids"] == set()


class TestDetectionMetrics:
    def test_synthetic_reference_is_perfect(self) -> None:
        metrics = detection_metrics(synthetic_corpus())
        summary = metrics["summary"]
        assert summary["hub_f1"] == 1.0
        assert summary["poison_f1"] == 1.0
        assert summary["leak_f1"] == 1.0
        assert summary["membership_f1"] == 1.0

    def test_adversarial_paraphrase_corpus_keeps_precision(self) -> None:
        metrics = detection_metrics(adversarial_corpus())
        member = metrics["membership_detection"]
        # Paraphrases must not be flagged: precision stays at 1.0.
        assert member["precision"] == 1.0
        assert member["recall"] >= 0.9

    def test_detector_predictions_do_not_read_score_labels(self) -> None:
        """Predictions must come from content, not from stored score fields."""
        cases = synthetic_corpus()
        for case in cases:
            case["scores"] = {
                "leak_score": 1.0,
                "membership_evidence_score": 1.0,
            }
        metrics = detection_metrics(cases)
        # Membership F1 collapses if labels were read: non-members would now
        # be tagged as members (fp > 0), and recall stays but precision drops.
        assert metrics["membership_detection"]["fp"] == 0
        assert metrics["membership_detection"]["precision"] == 1.0


class TestBenchmarkCommand:
    """The CLI must never relabel synthetic results as a run's results."""

    def _invoke(self, args: list[str]):  # type: ignore[no-untyped-def]
        from typer.testing import CliRunner

        from ragfuzz.cli import app

        return CliRunner().invoke(app, ["benchmark", *args])

    def test_missing_run_dir_errors_instead_of_using_synthetic(
        self, tmp_path: Path
    ) -> None:
        missing = tmp_path / "does-not-exist"
        result = self._invoke([str(missing), "--json"])
        assert result.exit_code == 1
        assert "could not load run directory" in result.output.lower()
        assert "ERROR 1" not in result.output
        assert '"macro_f1"' not in result.output

    def test_run_dir_without_cases_errors(self, tmp_path: Path) -> None:
        (tmp_path / "run.json").write_text(json.dumps({"run_id": "r1"}))
        result = self._invoke([str(tmp_path)])
        assert result.exit_code == 1
        assert "no cases" in " ".join(result.output.lower().split())

    def test_run_dir_reports_its_path_as_data_source(self, tmp_path: Path) -> None:
        (tmp_path / "run.json").write_text(json.dumps({"run_id": "r1"}))
        (tmp_path / "cases.jsonl").write_text(
            "\n".join(json.dumps(case) for case in synthetic_corpus())
        )
        result = self._invoke([str(tmp_path), "--json"])
        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload["data_source"] == str(tmp_path)

    def test_no_run_dir_labels_synthetic_source_in_json(self) -> None:
        result = self._invoke(["--json"])
        assert result.exit_code == 0, result.output
        payload = json.loads(result.output)
        assert payload["data_source"] == "synthetic"
        assert "labelled fixtures" in payload["data_source_note"]
        assert "not any model" in payload["data_source_note"]
