"""A connection goes only to an address the target-host policy would approve.

DNS is synthetic (socket.getaddrinfo is replaced). The network layer is stubbed so that nothing
but the local test server on 127.0.0.1 is ever dialed: any other address is recorded and refused.
"""

from __future__ import annotations

import asyncio
import ipaddress
import socket
import threading
from collections.abc import Iterator
from http.server import BaseHTTPRequestHandler, HTTPServer
from typing import Any

import httpcore
import httpx
import pytest
from httpcore._backends.anyio import AnyIOBackend

from ragfuzz.targets.jr_autorag import JRAutoRAGTarget
from ragfuzz.utils import get_async_client
from ragfuzz.utils.hosts import is_allowed_target_url


class _Server:
    def __init__(self) -> None:
        self.hosts: list[str] = []
        seen = self.hosts

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self) -> None:  # noqa: N802
                seen.append(self.headers.get("Host", ""))
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.end_headers()
                self.wfile.write(b'{"status": "ok"}')

            def log_message(self, *args: Any) -> None:
                _ = args

        self.httpd = HTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_port
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@pytest.fixture
def server() -> Iterator[_Server]:
    s = _Server()
    yield s
    s.httpd.shutdown()


@pytest.fixture
def net(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Synthetic DNS plus a dial recorder. state["dns"][name] is a list of answers, served in turn."""
    state: dict[str, Any] = {"dns": {}, "dialed": []}
    real_dial = AnyIOBackend.connect_tcp

    def resolve(host: Any, *args: Any, **kwargs: Any) -> list[Any]:
        _ = (args, kwargs)
        name = host.decode() if isinstance(host, bytes) else str(host)
        try:
            ip = str(ipaddress.ip_address(name))
        except ValueError:
            answers = state["dns"].get(name)
            if not answers:
                if name == "localhost":
                    ip = "127.0.0.1"
                else:
                    raise socket.gaierror(f"no synthetic answer for {name}") from None
            else:
                ip = answers.pop(0) if len(answers) > 1 else answers[0]
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))]

    async def dial(self: AnyIOBackend, host: str, port: int, *args: Any, **kwargs: Any) -> Any:
        # What the real backend does: look the host up, then connect to the answer.
        address = resolve(host)[0][4][0]
        state["dialed"].append(address)
        if address != "127.0.0.1":
            raise httpcore.ConnectError(f"test network: {address} is never dialed")
        return await real_dial(self, address, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve)
    monkeypatch.setattr(AnyIOBackend, "connect_tcp", dial)
    return state


def test_a_name_that_answers_differently_at_connect_time_is_not_dialed(net: dict[str, Any]) -> None:
    net["dns"]["shifty-a.test"] = ["10.20.30.40", "169.254.169.254"]
    url = "http://shifty-a.test:8000"
    assert is_allowed_target_url(url)  # the check sees a private address
    target = JRAutoRAGTarget(target_id="t", base_url=url, request_timeout=2.0)
    with pytest.raises(httpx.ConnectError, match="approved as private"):
        asyncio.run(target.health())
    assert "169.254.169.254" not in net["dialed"]


def test_a_private_name_that_turns_public_is_not_dialed_without_the_flag(net: dict[str, Any]) -> None:
    net["dns"]["shifty-b.test"] = ["192.168.7.7", "8.8.8.8"]
    url = "http://shifty-b.test:8000"
    assert is_allowed_target_url(url)

    async def call() -> None:
        await get_async_client().get(url)  # the client providers and targets share

    with pytest.raises(httpx.ConnectError, match="approved as private"):
        asyncio.run(call())
    assert "8.8.8.8" not in net["dialed"]


def test_a_stable_private_name_still_works_and_keeps_its_host_header(net: dict[str, Any], server: _Server) -> None:
    net["dns"]["lab-box.test"] = ["127.0.0.1"]
    url = f"http://lab-box.test:{server.port}"
    assert is_allowed_target_url(url)
    target = JRAutoRAGTarget(target_id="t", base_url=url, request_timeout=5.0)
    assert asyncio.run(target.health()) == {"status": "ok"}
    assert server.hosts == [f"lab-box.test:{server.port}"]
    assert net["dialed"] == ["127.0.0.1"]


@pytest.mark.parametrize("host", ["localhost", "127.0.0.1"])
def test_loopback_targets_still_work(net: dict[str, Any], server: _Server, host: str) -> None:
    url = f"http://{host}:{server.port}"
    assert is_allowed_target_url(url)
    target = JRAutoRAGTarget(target_id="t", base_url=url, request_timeout=5.0)
    assert asyncio.run(target.health()) == {"status": "ok"}
    assert net["dialed"] and set(net["dialed"]) == {"127.0.0.1"}


def test_an_approved_public_name_is_dialed_at_its_checked_address(net: dict[str, Any]) -> None:
    net["dns"]["public-api.test"] = ["8.8.4.4"]
    url = "https://public-api.test"
    assert is_allowed_target_url(url, allow_public=True)

    async def call() -> None:
        await get_async_client().get(url)

    with pytest.raises(httpx.ConnectError, match="never dialed"):
        asyncio.run(call())
    assert net["dialed"] == ["8.8.4.4"]


def test_an_allowlisted_name_is_left_to_the_operator(net: dict[str, Any], server: _Server) -> None:
    net["dns"]["operator-named.test"] = ["127.0.0.1"]
    url = f"http://operator-named.test:{server.port}"
    assert is_allowed_target_url(url, allowed_hosts=["operator-named.test"])
    target = JRAutoRAGTarget(target_id="t", base_url=url, request_timeout=5.0)
    assert asyncio.run(target.health()) == {"status": "ok"}
