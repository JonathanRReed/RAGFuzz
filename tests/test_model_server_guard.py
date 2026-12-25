"""The guard in conftest.py that keeps tests off real model servers."""

import socket

import pytest


@pytest.mark.usefixtures("no_model_server")
def test_tests_cannot_reach_a_real_model_server() -> None:
    """The guard in conftest.py: a chat request here could load a model of many gigabytes."""
    for host, port in (("127.0.0.1", 11434), ("localhost", 1234)):
        with pytest.raises(ConnectionRefusedError, match="conftest"):
            socket.create_connection((host, port), timeout=1)
    with socket.create_server(("127.0.0.1", 0)) as server:
        socket.create_connection(server.getsockname(), timeout=1).close()
