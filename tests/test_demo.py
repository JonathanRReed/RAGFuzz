"""Tests for the restored FastAPI demo surface."""

from __future__ import annotations

import json
from importlib import import_module
from importlib import util as importlib_util
from typing import Any

import httpx
import pytest

DEMO_SPEC = importlib_util.find_spec("ragfuzz.demo")
FASTAPI_SPEC = importlib_util.find_spec("fastapi")

DEMO_NOTICE_FRAGMENT = "not measured results from the selected model"


@pytest.fixture(autouse=True)
def _no_model_server(monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep demo tests hermetic: no provider discovery or model sample over the network."""

    if DEMO_SPEC is None:
        return

    from ragfuzz.demo import app as demo_app
    from ragfuzz.demo.state import DemoState

    async def fake_refresh(self: DemoState) -> list[dict[str, Any]]:
        providers = self._build_providers()  # noqa: SLF001
        for provider in providers:
            provider.update({"status": "offline", "models": [], "models_available": 0})
        providers[1].update(
            {
                "status": "ready",
                "default_model": "fake-chat-model",
                "selected_model": "fake-chat-model",
                "models": ["fake-chat-model"],
                "models_available": 1,
            }
        )
        with self._lock:  # noqa: SLF001
            self._providers = providers  # noqa: SLF001
        return providers

    async def fake_sample(_status_data: dict[str, Any]) -> dict[str, Any]:
        return {
            "status": "ready",
            "provider_id": "ollama",
            "model": "fake-chat-model",
            "message": "Local provider sample completed.",
            "response": "RAGFuzz provider ready",
        }

    async def refuse_network(*_args: Any, **_kwargs: Any) -> httpx.Response:
        raise AssertionError("demo tests must not contact a model server")

    monkeypatch.setattr(DemoState, "refresh_providers", fake_refresh)
    monkeypatch.setattr(demo_app, "_run_provider_sample", fake_sample)
    monkeypatch.setattr(httpx.AsyncClient, "send", refuse_network)


def _stream_events(text: str) -> dict[str, list[dict[str, Any]]]:
    events: dict[str, list[dict[str, Any]]] = {}
    for block in text.strip().split("\n\n"):
        lines = block.splitlines()
        name = lines[0].removeprefix("event: ")
        data = json.loads(lines[1].removeprefix("data: "))
        events.setdefault(name, []).append(data)
    return events


@pytest.mark.skipif(
    DEMO_SPEC is None,
    reason="ragfuzz.demo is not present yet.",
)
@pytest.mark.skipif(
    FASTAPI_SPEC is None,
    reason="FastAPI is not installed in this environment.",
)
def test_demo_headers_and_payload_do_not_expose_synthetic_secrets() -> None:
    from fastapi.testclient import TestClient

    demo_module = import_module("ragfuzz.demo")
    app_factory = getattr(demo_module, "create_app", None)

    if app_factory is None:
        pytest.skip("Expected demo app factory is not exposed.")

    client = TestClient(base_url="http://127.0.0.1:8765", app=app_factory())
    page_response = client.get("/")
    status_response = client.get("/api/status")
    stream_response = client.get("/api/runs/demo/stream")

    assert page_response.headers["x-content-type-options"] == "nosniff"
    assert page_response.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in page_response.headers["content-security-policy"]
    assert status_response.headers["cache-control"] == "no-store"
    assert "sk-demo" not in stream_response.text
    assert "Bearer" not in stream_response.text


def test_demo_stream_get_rejects_out_of_range_counts() -> None:
    from fastapi.testclient import TestClient

    from ragfuzz.demo import create_app

    client = TestClient(base_url="http://127.0.0.1:8765", app=create_app(), raise_server_exceptions=False)

    too_many_cases = client.get("/api/runs/demo/stream?cases=99")
    too_many_failures = client.get("/api/runs/demo/stream?failures=99")
    negative_cases = client.get("/api/runs/demo/stream?cases=-1")

    assert too_many_cases.status_code == 400
    assert too_many_cases.json()["detail"] == "cases must be between 1 and 12"
    assert too_many_failures.status_code == 400
    assert too_many_failures.json()["detail"] == "failures must be between 0 and 12"
    assert negative_cases.status_code == 400
    assert negative_cases.json()["detail"] == "cases must be between 1 and 12"


def test_choosing_a_model_rejects_malformed_json() -> None:
    from fastapi.testclient import TestClient

    from ragfuzz.demo import create_app

    client = TestClient(base_url="http://127.0.0.1:8765", app=create_app(), raise_server_exceptions=False)

    model_response = client.post(
        "/api/providers/ollama/model",
        content="{",
        headers={"content-type": "application/json"},
    )
    assert model_response.status_code == 400


def test_demo_reports_are_labelled_as_generated_demo_data() -> None:
    from fastapi.testclient import TestClient

    from ragfuzz.demo import create_app

    client = TestClient(base_url="http://127.0.0.1:8765", app=create_app())
    stream = client.get("/api/runs/demo/stream?scenario=leakage&cases=2&failures=1")
    assert stream.status_code == 200
    completed_run = _stream_events(stream.text)["complete"][0]["run"]
    run_id = completed_run["run_id"]

    assert completed_run["synthetic"] is True
    assert completed_run["data_source"] == "demo"
    assert completed_run["report_data"]["synthetic"] is True
    assert completed_run["report_data"]["data_source"] == "demo"
    assert completed_run["run_data"]["config"]["default_model"] == "fake-chat-model"

    report = client.get(f"/api/reports/{run_id}").json()
    assert report["synthetic"] is True
    assert report["data_source"] == "demo"
    assert DEMO_NOTICE_FRAGMENT in report["data_source_note"]
    assert report["metadata"]["extra"]["synthetic"] is True

    run_detail = client.get(f"/api/runs/{run_id}").json()
    assert run_detail["synthetic"] is True
    assert run_detail["data_source"] == "demo"

    for suffix in ["html", "md", "md/raw"]:
        rendered = client.get(f"/api/reports/{run_id}/{suffix}")
        assert rendered.status_code == 200
        assert DEMO_NOTICE_FRAGMENT in rendered.text, suffix

    recent = client.get("/api/runs/recent").json()["items"]
    assert recent
    assert all(item["synthetic"] is True for item in recent)
    assert all(item["data_source"] == "demo" for item in recent)


def test_demo_dashboard_labels_runs_as_demo_data() -> None:
    from fastapi.testclient import TestClient

    from ragfuzz.demo import create_app

    client = TestClient(base_url="http://127.0.0.1:8765", app=create_app())
    page = client.get("/")

    assert page.status_code == 200
    assert DEMO_NOTICE_FRAGMENT in page.text
    assert "(demo data)" in page.text

    script = client.get("/static/dashboard.js")
    assert script.status_code == 200
    assert "data_source_note" in script.text
    assert "(demo data)" in script.text


def test_routes_that_are_gone_and_a_link_out_of_the_runs_folder(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from ragfuzz.demo import create_app

    outside = tmp_path / "outside"
    outside.mkdir()
    (outside / "run.json").write_text('{"run_id": "outside"}')
    runs = tmp_path / "runs"
    (runs / "mine").mkdir(parents=True)
    (runs / "mine" / "run.json").write_text('{"run_id": "mine", "suite": {"name": "s"}}')
    (runs / "link").symlink_to(outside)
    client = TestClient(base_url="http://127.0.0.1:8765", app=create_app(runs_dir=runs))

    assert client.post("/api/compare", json={}).status_code == 405
    assert client.post("/api/runs/demo/stream", json={}).status_code == 405
    assert [run["run_id"] for run in client.get("/api/runs/local").json()["items"]] == ["mine"]
    assert client.get("/api/local-runs/mine").status_code == 200
    assert client.get("/api/local-runs/outside").status_code == 404
    assert client.get("/api/local-runs/link").status_code == 404


def test_an_unreadable_folder_or_a_link_hides_no_other_run(tmp_path) -> None:
    from fastapi.testclient import TestClient

    from ragfuzz.demo import create_app

    runs = tmp_path / "runs"
    outside = tmp_path / "outside"
    for folder in (runs / "good", runs / "locked", outside / "sub"):
        folder.mkdir(parents=True)
        (folder / "run.json").write_text('{"run_id": "good", "suite": {"name": "s"}}')
    (runs / "alias").symlink_to(runs / "good")
    (runs / "circle").symlink_to(runs / "circle")
    (runs / "into_locked").symlink_to(outside / "sub")
    locked = [runs / "locked", outside]
    for folder in locked:
        folder.chmod(0)
    try:
        client = TestClient(base_url="http://127.0.0.1:8765", app=create_app(runs_dir=runs))
        listed = client.get("/api/runs/local").json()["items"]
        assert {run["run_id"] for run in listed} == {"good"}
        # A link to a run next to it opens under its own name.
        assert client.get("/api/local-runs/alias").json()["run_id"] == "good"
        assert client.get("/api/local-runs/good").status_code == 200
        for name in ("missing", "locked", "circle", "into_locked"):
            assert client.get(f"/api/local-runs/{name}").status_code == 404, name
        watch = client.get("/api/runs/local/watch?interval=0.5&max_events=1")
        assert "event: snapshot" in watch.text
    finally:
        for folder in locked:
            folder.chmod(0o755)
