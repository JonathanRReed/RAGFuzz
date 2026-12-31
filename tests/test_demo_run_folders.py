"""How the demo lists the runs in ``runs/`` in odd folders."""

from __future__ import annotations

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from ragfuzz.demo import create_app

META = '{"run_id": "x", "timestamp": "2026-01-01T00:00:00Z", "suite": {"name": "s"}}'


def _run(folder: Path) -> Path:
    folder.mkdir(parents=True)
    (folder / "run.json").write_text(META)
    return folder


def _look(runs: Path, *names: str) -> tuple[set[str], list[int]]:
    client = TestClient(base_url="http://127.0.0.1:8765", app=create_app(runs_dir=runs))
    listed = client.get("/api/runs/local")
    watch = client.get("/api/runs/local/watch?max_events=1")
    assert (listed.status_code, watch.status_code) == (200, 200)
    codes = [client.get(f"/api/local-runs/{name}").status_code for name in names]
    return {run["run_id"] for run in listed.json()["items"]}, codes


@pytest.mark.parametrize("kind", ["missing", "file", "dead link", "link to itself"])
def test_runs_is_no_folder(tmp_path: Path, kind: str) -> None:
    runs = tmp_path / "runs"
    if kind == "file":
        runs.write_text("x")
    elif kind == "dead link":
        runs.symlink_to(tmp_path / "nowhere")
    elif kind == "link to itself":
        runs.symlink_to(runs)
    assert _look(runs, "a") == (set(), [404])


@pytest.mark.parametrize("mode", [0o000, 0o111, 0o444])
def test_runs_that_cannot_be_read(tmp_path: Path, mode: int) -> None:
    _run(tmp_path / "runs" / "a")
    os.chmod(tmp_path / "runs", mode)
    try:
        assert _look(tmp_path / "runs", "a") == (set(), [404])
    finally:
        os.chmod(tmp_path / "runs", 0o755)


def test_links_inside_runs(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    _run(runs / "a")
    _run(runs / "a" / "deep")
    _run(tmp_path / "out")
    _run(tmp_path / "runs-2" / "b")
    for name, to in {
        "out1": tmp_path / "out",
        "out2": Path("../out"),
        "chain": runs / "out1",
        "prefix": tmp_path / "runs-2" / "b",
        "deep": runs / "a" / "deep",
        "up": tmp_path,
        "self": runs,
        "ok": Path("a"),
        "ok2": runs / "ok",
    }.items():
        (runs / name).symlink_to(to)
    bad = ["out1", "out2", "chain", "prefix", "deep", "up", "self", "..", "%2e%2e", "a%2Fdeep"]
    assert _look(runs, "a", "ok", "ok2", *bad) == ({"a"}, [200] * 3 + [404] * len(bad))
    (tmp_path / "runs-link").symlink_to(runs)
    assert _look(tmp_path / "runs-link", "a", "ok", *bad) == ({"a"}, [200] * 2 + [404] * len(bad))


def test_unreadable_files_hide_no_other_run(tmp_path: Path) -> None:
    runs = tmp_path / "runs"
    for name in ("good", "no_run_json", "no_cases"):
        _run(runs / name)
        (runs / name / "cases.jsonl").write_text("")
    (runs / "no_run_json" / "run.json").chmod(0)
    (runs / "no_cases" / "cases.jsonl").chmod(0)
    (_run(runs / "loop_cases") / "cases.jsonl").symlink_to(runs / "loop_cases" / "cases.jsonl")
    listed, codes = _look(runs, "good", "no_run_json", "no_cases")
    assert "good" in listed and codes == [200, 404, 404]
