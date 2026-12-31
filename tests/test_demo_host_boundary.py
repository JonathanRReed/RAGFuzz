"""The local demo answers only the host names it is meant to be reached by."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from typer.testing import CliRunner

from ragfuzz.demo import create_app
from ragfuzz.demo.state import DemoState

SYNTHETIC_PROMPT = "SYNTHETIC-SYSTEM-PROMPT-7f3a"


def _runs(tmp_path: Path) -> Path:
    run = tmp_path / "runs" / "20260101_000000_synth"
    run.mkdir(parents=True)
    (run / "run.json").write_text(
        json.dumps(
            {
                "run_id": "20260101_000000_synth",
                "timestamp": "2026-01-01T00:00:00Z",
                "suite": {"name": "synthetic", "target_context": {"system_prompt": SYNTHETIC_PROMPT}},
            }
        )
    )
    return tmp_path / "runs"


def _get(client: TestClient, path: str, host: str) -> Any:
    return client.get(path, headers={"Host": host})


@pytest.mark.parametrize("host", ["127.0.0.1:8765", "localhost:8765", "[::1]:8765", "LOCALHOST"])
def test_loopback_names_still_read_local_runs(tmp_path: Path, host: str) -> None:
    client = TestClient(create_app(runs_dir=_runs(tmp_path)))
    listed = _get(client, "/api/runs/local", host)
    assert listed.status_code == 200
    run_id = listed.json()["items"][0]["run_id"]
    detail = _get(client, f"/api/local-runs/{run_id}", host)
    assert detail.status_code == 200
    assert SYNTHETIC_PROMPT in detail.text


@pytest.mark.parametrize("host", ["unrelated.example:8765", "unrelated.example", "127.0.0.1.unrelated.example"])
def test_other_host_names_get_no_local_run_data(tmp_path: Path, host: str) -> None:
    client = TestClient(create_app(runs_dir=_runs(tmp_path)))
    for path in ("/api/runs/local", "/api/local-runs/20260101_000000_synth", "/"):
        response = _get(client, path, host)
        assert response.status_code == 400, (path, response.status_code)
        assert SYNTHETIC_PROMPT not in response.text


class _StateWithModel(DemoState):
    async def refresh_providers(self) -> list[dict[str, Any]]:
        for provider in self._providers:
            provider["status"] = "online"
            provider["models"] = ["synthetic-model"]
        return self._providers


def test_model_choice_still_works_as_json(tmp_path: Path) -> None:
    client = TestClient(create_app(state=_StateWithModel(runs_dir=tmp_path)), base_url="http://127.0.0.1:8765")
    response = client.post("/api/providers/ollama/model", json={"model_id": "synthetic-model"})
    assert response.status_code == 200
    assert response.json()["provider"]["selected_model"] == "synthetic-model"


@pytest.mark.parametrize("content_type", ["text/plain", "application/x-www-form-urlencoded", None])
def test_model_choice_refuses_bodies_a_cross_site_form_can_send(tmp_path: Path, content_type: str | None) -> None:
    state = _StateWithModel(runs_dir=tmp_path)
    client = TestClient(create_app(state=state), base_url="http://127.0.0.1:8765")
    headers = {"Content-Type": content_type} if content_type else {}
    response = client.post(
        "/api/providers/ollama/model", content='{"model_id": "synthetic-model"}', headers=headers
    )
    assert response.status_code == 415
    assert "ollama" not in state._selected_models


def _demo_app(monkeypatch: pytest.MonkeyPatch, *args: str) -> Any:
    import uvicorn

    from ragfuzz.cli import app as cli_app

    captured: dict[str, Any] = {}
    monkeypatch.setattr(uvicorn, "run", lambda app, **kw: captured.update(app=app, **kw))
    result = CliRunner().invoke(cli_app, ["demo", "--no-open", *args])
    assert result.exit_code == 0, result.output
    return captured["app"]


def test_cli_demo_on_loopback_refuses_other_names(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(_demo_app(monkeypatch))
    assert _get(client, "/api/runs/recent", "127.0.0.1:8765").status_code == 200
    assert _get(client, "/api/runs/recent", "localhost:8765").status_code == 200
    assert _get(client, "/api/runs/recent", "unrelated.example:8765").status_code == 400


def test_cli_demo_on_a_network_address_answers_any_name(monkeypatch: pytest.MonkeyPatch) -> None:
    client = TestClient(_demo_app(monkeypatch, "--host", "0.0.0.0"))
    for host in ("192.168.1.20:8765", "workstation.lan:8765", "127.0.0.1:8765"):
        assert _get(client, "/api/runs/recent", host).status_code == 200, host
