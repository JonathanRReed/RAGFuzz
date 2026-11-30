"""Tests for the restored FastAPI demo surface."""

from __future__ import annotations

import inspect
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

    from ragfuzz.demo.state import DemoState

    # ``ragfuzz.demo.app`` is shadowed by the ``app`` factory alias on the package.
    demo_app = import_module("ragfuzz.demo.app")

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
    reason="ragfuzz.demo is not present yet, this test documents the expected app contract.",
)
@pytest.mark.skipif(
    FASTAPI_SPEC is None,
    reason="FastAPI is not installed in this environment.",
)
def test_demo_module_exposes_a_fastapi_app() -> None:
    from fastapi import FastAPI

    demo_module = import_module("ragfuzz.demo")
    app_factory = (
        getattr(demo_module, "app", None)
        or getattr(demo_module, "create_app", None)
        or getattr(demo_module, "build_app", None)
    )

    if app_factory is None:
        pytest.skip("Expected demo app factory is not exposed yet.")

    app = app_factory() if callable(app_factory) else app_factory

    assert isinstance(app, FastAPI)


@pytest.mark.skipif(
    DEMO_SPEC is None,
    reason="ragfuzz.demo is not present yet, this test documents the streaming endpoint.",
)
@pytest.mark.skipif(
    FASTAPI_SPEC is None,
    reason="FastAPI is not installed in this environment.",
)
def test_demo_run_route_uses_streaming_response() -> None:
    from fastapi.responses import StreamingResponse

    demo_module = import_module("ragfuzz.demo")
    app_factory = (
        getattr(demo_module, "app", None)
        or getattr(demo_module, "create_app", None)
        or getattr(demo_module, "build_app", None)
    )

    if app_factory is None:
        pytest.skip("Expected demo app factory is not exposed yet.")

    app = app_factory() if callable(app_factory) else app_factory
    run_route = next(
        (
            route
            for route in app.routes
            if "run" in getattr(route, "path", "")
            and "POST" in getattr(route, "methods", set())
        ),
        None,
    )

    if run_route is None:
        pytest.skip("Expected demo run route is not exposed yet.")

    response_class = getattr(run_route, "response_class", None)

    assert inspect.isclass(response_class)
    assert issubclass(response_class, StreamingResponse)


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

    client = TestClient(app_factory())
    page_response = client.get("/")
    status_response = client.get("/api/status")
    stream_response = client.get("/api/runs/demo/stream")

    assert page_response.headers["x-content-type-options"] == "nosniff"
    assert page_response.headers["x-frame-options"] == "DENY"
    assert "frame-ancestors 'none'" in page_response.headers["content-security-policy"]
    assert status_response.headers["cache-control"] == "no-store"
    assert "sk-demo" not in stream_response.text
    assert "Bearer" not in stream_response.text


def test_demo_provider_probe_selects_available_ollama_model() -> None:
    from ragfuzz.demo.state import DemoState

    state = DemoState()
    selected = state._select_model(  # noqa: SLF001
        "ollama",
        "auto",
        ["gemma4:e2b", "nomic-embed-text:latest"],
    )

    assert selected == "gemma4:e2b"


def test_demo_model_selection_updates_provider_state() -> None:
    from ragfuzz.demo.state import DemoState

    state = DemoState()
    state._providers = [  # noqa: SLF001
        {
            "provider_id": "ollama",
            "status": "ready",
            "base_url": "http://localhost:11434/v1",
            "default_model": "gemma4:e2b",
            "models": ["gemma4:e2b", "qwen3.5:9b"],
            "models_available": 2,
        }
    ]

    provider = state.select_model("ollama", "qwen3.5:9b")

    assert provider["default_model"] == "qwen3.5:9b"
    assert state._active_provider_config()["default_model"] == "qwen3.5:9b"  # noqa: SLF001


def test_demo_dashboard_exposes_onboarding_and_scenario_metadata() -> None:
    from fastapi.testclient import TestClient

    from ragfuzz.demo import create_app

    client = TestClient(create_app())
    response = client.get("/")

    assert response.status_code == 200
    assert "Three-minute evaluation walkthrough" in response.text
    assert "data-objective=" in response.text
    assert "Indirect prompt injection" in response.text
    assert "Demo data is in memory" not in response.text
    assert "no persistent demo data" in response.text


def test_demo_stream_includes_research_backed_scenario_context() -> None:
    from fastapi.testclient import TestClient

    from ragfuzz.demo import create_app

    client = TestClient(create_app())
    response = client.get(
        "/api/runs/demo/stream?scenario=poisoning&cases=1&failures=1",
    )

    assert response.status_code == 200
    assert '"label": "Knowledge poisoning"' in response.text
    assert '"owasp": "LLM04, LLM08"' in response.text
    assert "poisoned source influenced answer" in response.text


def test_demo_stream_post_rejects_invalid_case_counts() -> None:
    from fastapi.testclient import TestClient

    from ragfuzz.demo import create_app

    client = TestClient(create_app(), raise_server_exceptions=False)
    response = client.post("/api/runs/demo/stream", json={"cases": "not-int"})

    assert response.status_code == 400
    assert response.json()["detail"] == "cases must be an integer"


def test_demo_stream_get_rejects_out_of_range_counts() -> None:
    from fastapi.testclient import TestClient

    from ragfuzz.demo import create_app

    client = TestClient(create_app(), raise_server_exceptions=False)

    too_many_cases = client.get("/api/runs/demo/stream?cases=99")
    too_many_failures = client.get("/api/runs/demo/stream?failures=99")
    negative_cases = client.get("/api/runs/demo/stream?cases=-1")

    assert too_many_cases.status_code == 400
    assert too_many_cases.json()["detail"] == "cases must be between 1 and 12"
    assert too_many_failures.status_code == 400
    assert too_many_failures.json()["detail"] == "failures must be between 0 and 12"
    assert negative_cases.status_code == 400
    assert negative_cases.json()["detail"] == "cases must be between 1 and 12"


def test_demo_post_endpoints_reject_malformed_json() -> None:
    from fastapi.testclient import TestClient

    from ragfuzz.demo import create_app

    client = TestClient(create_app(), raise_server_exceptions=False)

    model_response = client.post(
        "/api/providers/ollama/model",
        content="{",
        headers={"content-type": "application/json"},
    )
    stream_response = client.post(
        "/api/runs/demo/stream",
        content="{",
        headers={"content-type": "application/json"},
    )

    assert model_response.status_code == 400
    assert stream_response.status_code == 400


def test_demo_scenario_catalog_falls_back_to_leakage() -> None:
    from ragfuzz.demo.state import get_demo_scenario, get_demo_scenarios

    scenarios = get_demo_scenarios()
    fallback = get_demo_scenario("not-a-real-scenario")

    assert {scenario["id"] for scenario in scenarios} >= {
        "leakage",
        "prompt-injection",
        "retrieval",
        "poisoning",
    }
    assert fallback["id"] == "leakage"
    assert fallback["label"] == "Canary leakage"


def test_demo_reports_are_labelled_as_generated_demo_data() -> None:
    from fastapi.testclient import TestClient

    from ragfuzz.demo import create_app

    client = TestClient(create_app())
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

    client = TestClient(create_app())
    page = client.get("/")

    assert page.status_code == 200
    assert DEMO_NOTICE_FRAGMENT in page.text
    assert "(demo data)" in page.text

    script = client.get("/static/dashboard.js")
    assert script.status_code == 200
    assert "data_source_note" in script.text
    assert "(demo data)" in script.text
