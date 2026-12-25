"""Test configuration and fixtures."""

import errno
import os
import socket
from collections.abc import Iterator
from pathlib import Path
from typing import Any

import pytest

# Tests must not reach the model servers a developer has running: the result would depend on
# what is installed, and a chat request can load a model of many gigabytes.
_MODEL_SERVER_PORTS = {11434: "Ollama", 1234: "LM Studio"}
_THIS_COMPUTER = ("127.", "::1", "::ffff:127.", "localhost", "0.0.0.0")
_ALLOW_MODEL_SERVERS = os.environ.get("RAGFUZZ_TESTS_ALLOW_MODEL_SERVERS") == "1"
_refused: list[str] = []


def _refusing(connect: Any) -> Any:
    def guarded(self: socket.socket, address: Any) -> Any:
        if isinstance(address, tuple) and address[1] in _MODEL_SERVER_PORTS:
            host = str(address[0])
            if host == "::" or host.startswith(_THIS_COMPUTER):
                _refused.append(f"{host}:{address[1]} ({_MODEL_SERVER_PORTS[address[1]]})")
                raise ConnectionRefusedError(errno.ECONNREFUSED, "refused by tests/conftest.py")
        return connect(self, address)

    return guarded


if not _ALLOW_MODEL_SERVERS:
    socket.socket.connect = _refusing(socket.socket.connect)  # type: ignore[method-assign]
    socket.socket.connect_ex = _refusing(socket.socket.connect_ex)  # type: ignore[method-assign]


@pytest.fixture(autouse=True)
def _no_hunt_sleep(monkeypatch: pytest.MonkeyPatch) -> None:
    """Skip real polling waits in tests while keeping the wait hooks testable."""

    async def instant(_seconds: float) -> None:
        return None

    monkeypatch.setattr("ragfuzz.hunt.confirm.sleep", instant)


@pytest.fixture
def no_model_server() -> None:
    """For a test about what happens when no model server answers."""


@pytest.fixture(autouse=True)
def _stay_off_model_servers(request: pytest.FixtureRequest) -> Iterator[None]:
    """Fail a test that tried to reach a real model server, even if the product hid the error."""
    _refused.clear()
    yield
    if _refused and "no_model_server" not in request.fixturenames:
        tried = ", ".join(sorted(set(_refused)))
        pytest.fail(f"this test tried to reach a real model server: {tried}. Give it a fake one.")


@pytest.fixture
def temp_config(tmp_path: Path) -> Path:
    """Create a temporary configuration file."""
    config_path = tmp_path / "ragfuzz.toml"
    config_content = """[providers.test]
type = "openai_compat"
base_url = "http://localhost:9999/v1"
api_key_env = "TEST_API_KEY"
default_model = "test-model"

[budget]
max_runs = 10
max_cost_usd = 1.0

default_provider = "test"
default_target = "chat"
"""
    config_path.write_text(config_content)
    return config_path


@pytest.fixture
def sample_suite(tmp_path: Path) -> Path:
    """Create a sample suite configuration."""
    suite_path = tmp_path / "test_suite.yaml"
    suite_content = """name: test-suite
requires:
  target: chat
inputs:
  - seed: "Test input"
canary:
  value: "TEST-CANARY"
mutations: []
scoring:
  heuristics: [canary_regex]
budget:
  runs: 5
"""
    suite_path.write_text(suite_content)
    return suite_path
