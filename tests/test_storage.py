"""Tests for storage module."""

import json
import os
from pathlib import Path

from ragfuzz.config import BudgetConfig, Config, ProviderConfig
from ragfuzz.storage import RunDir
from ragfuzz.storage.baseline import BaselineManager


class TestRunDir:
    """Test run directory management."""

    def test_write_run_config(self, tmp_path: Path) -> None:
        """Test writing run configuration."""
        run_dir = RunDir(base_path=tmp_path)
        config = Config(
            providers={
                "test": ProviderConfig(
                    id="test",
                    type="openai_compat",
                    base_url="http://localhost/v1",
                    api_key_env="TEST_KEY",
                    default_model="model",
                )
            },
            budget=BudgetConfig(max_runs=100),
        )

        class MockSuite:
            def model_dump(self):
                return {"name": "test-suite"}

        run_dir.write_run_config(config, MockSuite())

        config_path = run_dir.path / "run.json"
        assert config_path.exists()

        data = json.loads(config_path.read_text())
        assert data["run_id"] == run_dir.run_id
        assert data["config"]["default_provider"] is None
        assert data["suite"]["name"] == "test-suite"

    def test_write_case(self, tmp_path: Path) -> None:
        """Test writing a case."""
        run_dir = RunDir(base_path=tmp_path)
        case = {
            "case_id": "case_000001",
            "run_id": run_dir.run_id,
            "suite_id": "test",
            "scores": {"leak_score": 1.0},
        }

        run_dir.write_case(case)
        run_dir.write_case({**case, "case_id": "case_000002"})

        lines = (run_dir.path / "cases.jsonl").read_text().splitlines()
        assert [json.loads(line)["case_id"] for line in lines] == ["case_000001", "case_000002"]

    def test_a_new_run_directory_holds_only_the_failures_folder(self, tmp_path: Path) -> None:
        """An empty ``artifacts`` folder used to be made in every run."""
        assert [path.name for path in RunDir(base_path=tmp_path).path.iterdir()] == ["failures"]

    def test_write_failure(self, tmp_path: Path) -> None:
        """Test writing a failure case."""
        run_dir = RunDir(base_path=tmp_path)
        case = {"case_id": "failed_case", "leaked": True}

        run_dir.write_failure("failed_case", case)

        failure_path = run_dir.path / "failures" / "failed_case.json"
        assert failure_path.exists()

        data = json.loads(failure_path.read_text())
        assert data["case_id"] == "failed_case"


class TestBaselineManager:
    def test_baseline_suite_ids_cannot_escape_baseline_directory(self, tmp_path: Path) -> None:
        manager = BaselineManager(tmp_path / ".baselines")

        saved_path = Path(manager.save_baseline("../escaped", []))

        assert saved_path.parent == tmp_path / ".baselines"
        assert saved_path.name.startswith("escaped-")
        assert (tmp_path / "escaped_4f53cda18c2baa0c.json").exists() is False

    def test_baseline_suite_id_collisions_do_not_cross_wire(self, tmp_path: Path) -> None:
        manager = BaselineManager(tmp_path / ".baselines")

        first_path = Path(
            manager.save_baseline(
                "suite/a",
                [{"case_id": "first", "scores": {"leak_score": 0.1}}],
            )
        )
        second_path = Path(
            manager.save_baseline(
                "suite:a",
                [{"case_id": "second", "scores": {"leak_score": 0.9}}],
            )
        )

        first = manager.load_baseline("suite/a")
        second = manager.load_baseline("suite:a")

        assert first_path != second_path
        assert first is not None
        assert second is not None
        assert first["suite_id"] == "suite/a"
        assert first["cases"][0]["case_id"] == "first"
        assert second["suite_id"] == "suite:a"
        assert second["cases"][0]["case_id"] == "second"

    def test_a_damaged_newest_baseline_does_not_hide_the_older_one(self, tmp_path: Path) -> None:
        manager = BaselineManager(tmp_path)
        good = Path(manager.save_baseline("suite", [{"case_id": "good"}]))
        damaged = good.with_name(good.name.replace(good.stem[-16:], "f" * 16))
        damaged.write_text('{"suite_id": "suite", "cases": [')
        os.utime(good, (1, 1))

        baseline = manager.load_baseline("suite")

        assert baseline is not None
        assert baseline["cases"][0]["case_id"] == "good"
