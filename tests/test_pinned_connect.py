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
from http.server import BaseHTTPRequestHandler, HTTPServer, ThreadingHTTPServer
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


# --- Review follow-ups. Same rules as above: synthetic DNS, and only 127.0.0.1 is ever dialed. ---


class _KeepAliveServer:
    """Plain HTTP/1.1 server that keeps connections open and counts accepted connections."""

    protocol = "HTTP/1.1"

    def __init__(self) -> None:
        self.connections = 0
        self.hosts: list[str] = []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            protocol_version = outer.protocol

            def do_GET(self) -> None:  # noqa: N802
                outer.hosts.append(self.headers.get("Host", ""))
                self.send_response(200)
                self.send_header("Content-Length", "2")
                self.end_headers()
                self.wfile.write(b"ok")

            def log_message(self, *args: Any) -> None:
                _ = args

        class Server(ThreadingHTTPServer):
            daemon_threads = True

            def get_request(self) -> Any:
                outer.connections += 1
                return super().get_request()

        self.httpd = Server(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_port
        threading.Thread(target=self.httpd.serve_forever, daemon=True).start()


@pytest.fixture
def keepalive_server() -> Iterator[_KeepAliveServer]:
    s = _KeepAliveServer()
    yield s
    s.httpd.shutdown()


def test_environment_proxy_is_still_used_when_trust_env_is_on(
    net: dict[str, Any], keepalive_server: _KeepAliveServer, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ragfuzz.utils import close_client

    proxy = keepalive_server
    net["dns"]["proxied.test"] = ["10.9.9.9"]
    url = f"http://proxied.test:{proxy.port + 1}/"
    assert is_allowed_target_url(url)
    for name in (
        "HTTP_PROXY",
        "http_proxy",
        "HTTPS_PROXY",
        "https_proxy",
        "ALL_PROXY",
        "all_proxy",
    ):
        monkeypatch.delenv(name, raising=False)
    monkeypatch.delenv("NO_PROXY", raising=False)
    monkeypatch.delenv("no_proxy", raising=False)
    monkeypatch.setenv("HTTP_PROXY", f"http://127.0.0.1:{proxy.port}")
    monkeypatch.setenv("RAGFUZZ_HTTP_TRUST_ENV", "true")

    async def call() -> httpx.Response:
        try:
            return await get_async_client().get(url)
        finally:
            await close_client()

    response = asyncio.run(call())
    assert response.status_code == 200
    assert proxy.hosts == [f"proxied.test:{proxy.port + 1}"]
    assert "10.9.9.9" not in net["dialed"]


def test_names_on_the_same_address_do_not_share_a_connection(
    net: dict[str, Any], keepalive_server: _KeepAliveServer
) -> None:
    from ragfuzz.utils import close_client

    net["dns"]["one.test"] = ["127.0.0.1"]
    net["dns"]["two.test"] = ["127.0.0.1"]
    port = keepalive_server.port
    assert is_allowed_target_url(f"http://one.test:{port}")
    assert is_allowed_target_url(f"http://two.test:{port}")

    async def call() -> None:
        client = get_async_client()
        try:
            assert (await client.get(f"http://one.test:{port}/")).status_code == 200
            assert (await client.get(f"http://one.test:{port}/")).status_code == 200
            assert keepalive_server.connections == 1  # same name reuses its connection
            assert (await client.get(f"http://two.test:{port}/")).status_code == 200
        finally:
            await close_client()

    asyncio.run(call())
    assert keepalive_server.connections == 2
    assert keepalive_server.hosts == [
        f"one.test:{port}",
        f"one.test:{port}",
        f"two.test:{port}",
    ]


def test_a_public_name_that_stops_resolving_raises_connect_error(net: dict[str, Any]) -> None:
    from ragfuzz.utils import close_client

    net["dns"]["gone.test"] = ["8.8.4.4"]
    url = "https://gone.test"
    assert is_allowed_target_url(url, allow_public=True)
    net["dns"]["gone.test"] = []

    async def call() -> None:
        try:
            await get_async_client().get(url)
        finally:
            await close_client()

    with pytest.raises(httpx.ConnectError):
        asyncio.run(call())
    assert net["dialed"] == []


def test_a_silent_first_address_falls_back_to_the_next(
    net: dict[str, Any], server: _Server, monkeypatch: pytest.MonkeyPatch
) -> None:
    from ragfuzz.utils import close_client

    def resolve_both(host: Any, *args: Any, **kwargs: Any) -> list[Any]:
        _ = (args, kwargs)
        name = host.decode() if isinstance(host, bytes) else str(host)
        if name == "two-addrs.test":
            return [
                (socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))
                for ip in ("10.0.0.1", "127.0.0.1")
            ]
        ip = name if name != "localhost" else "127.0.0.1"
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, 0))]

    stub_dial = AnyIOBackend.connect_tcp

    async def dial(self: AnyIOBackend, host: str, port: int, *args: Any, **kwargs: Any) -> Any:
        if host == "10.0.0.1":
            net["dialed"].append(host)
            raise httpcore.ConnectTimeout("test network: 10.0.0.1 does not answer")
        return await stub_dial(self, host, port, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", resolve_both)
    monkeypatch.setattr(AnyIOBackend, "connect_tcp", dial)
    url = f"http://two-addrs.test:{server.port}/"
    assert is_allowed_target_url(url)

    async def call() -> httpx.Response:
        try:
            return await get_async_client().get(url)
        finally:
            await close_client()

    assert asyncio.run(call()).status_code == 200
    assert net["dialed"] == ["10.0.0.1", "127.0.0.1"]


def test_a_slow_lookup_is_bounded_by_the_connect_timeout(
    net: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    import time

    from ragfuzz.utils import close_client

    net["dns"]["slow.test"] = ["127.0.0.1"]
    url = "http://slow.test:8000/"
    assert is_allowed_target_url(url)
    fast = socket.getaddrinfo

    def slow(host: Any, *args: Any, **kwargs: Any) -> list[Any]:
        name = host.decode() if isinstance(host, bytes) else str(host)
        if name == "slow.test":
            time.sleep(0.5)
        return fast(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", slow)

    async def call() -> None:
        try:
            await get_async_client().get(url, timeout=httpx.Timeout(5.0, connect=0.05))
        finally:
            await close_client()

    async def timed() -> float:
        started = time.monotonic()
        with pytest.raises(httpx.ConnectTimeout):
            await call()
        return time.monotonic() - started

    # Measured inside the loop: asyncio.run() waits at exit for the resolver thread to finish.
    assert asyncio.run(timed()) < 0.4


def test_env_tls_settings_are_not_read_when_trust_env_is_off(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Any
) -> None:
    from ragfuzz.utils import close_client

    monkeypatch.delenv("RAGFUZZ_HTTP_TRUST_ENV", raising=False)
    monkeypatch.delenv("SSL_CERT_DIR", raising=False)
    # A path that does not exist: reading it fails while the client is built.
    monkeypatch.setenv("SSL_CERT_FILE", str(tmp_path / "no-such-ca-bundle.pem"))

    async def call() -> None:
        try:
            get_async_client()
        finally:
            await close_client()

    asyncio.run(call())


def test_a_private_name_approved_with_allow_public_may_turn_public(
    net: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from ragfuzz.utils import close_client

    net["dns"]["moves.test"] = ["127.0.0.1"]
    url = "http://moves.test:8000/"
    assert is_allowed_target_url(url, allow_public=True)  # approved while private
    # The lookup at connect time answers with a public address, which allow_public permits.
    synthetic = socket.getaddrinfo

    def public_now(host: Any, *args: Any, **kwargs: Any) -> list[Any]:
        name = host.decode() if isinstance(host, bytes) else str(host)
        if name == "moves.test":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.4.4", 0))]
        return synthetic(host, *args, **kwargs)

    async def call() -> None:
        try:
            await get_async_client().get(url)
        finally:
            await close_client()

    monkeypatch.setattr(socket, "getaddrinfo", public_now)
    with pytest.raises(httpx.ConnectError, match="never dialed"):
        asyncio.run(call())
    assert "8.8.4.4" in net["dialed"]


def test_the_cli_cost_note_keeps_an_explicit_allow_public(
    net: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    from ragfuzz import pricing
    from ragfuzz.utils import close_client

    net["dns"]["noted.test"] = ["127.0.0.1"]
    url = "http://noted.test:8000/"
    assert is_allowed_target_url(url, allow_public=True)  # approved with the flag
    # The CLI cost note asks the same question without the flag, only to decide whether to print.
    pricing.is_allowed_target_url(url)
    synthetic = socket.getaddrinfo

    def public_now(host: Any, *args: Any, **kwargs: Any) -> list[Any]:
        name = host.decode() if isinstance(host, bytes) else str(host)
        if name == "noted.test":
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", ("8.8.4.4", 0))]
        return synthetic(host, *args, **kwargs)

    monkeypatch.setattr(socket, "getaddrinfo", public_now)

    async def call() -> None:
        try:
            await get_async_client().get(url)
        finally:
            await close_client()

    with pytest.raises(httpx.ConnectError, match="never dialed"):
        asyncio.run(call())
    assert "8.8.4.4" in net["dialed"]


def test_an_idna_name_approved_in_ascii_is_still_checked_at_connect_time(
    net: dict[str, Any],
) -> None:
    net["dns"]["xn--bcher-kva.test"] = ["10.20.30.40", "169.254.169.254"]
    url = "http://xn--bcher-kva.test:8000"
    assert is_allowed_target_url(url)  # the check sees a private address
    target = JRAutoRAGTarget(target_id="t", base_url=url, request_timeout=2.0)
    with pytest.raises(httpx.ConnectError, match="approved as private"):
        asyncio.run(target.health())
    assert "169.254.169.254" not in net["dialed"]


def test_a_unicode_wildcard_allowlist_entry_still_matches() -> None:
    from ragfuzz.utils.hosts import host_matches_allowlist

    assert host_matches_allowlist("api.bücher.test", ["*.bücher.test"])
    assert not host_matches_allowlist("bücher.test", ["*.bücher.test"])


def test_the_cost_note_keeps_an_allowlisted_name_with_the_operator(
    net: dict[str, Any], server: _Server
) -> None:
    from ragfuzz import pricing

    net["dns"]["listed.test"] = ["127.0.0.1", "127.0.0.1"]
    url = f"http://listed.test:{server.port}"
    assert is_allowed_target_url(url, allowed_hosts=["listed.test"])  # approved by the allowlist
    # The CLI cost note asks the same question without the allowlist, only to decide whether to print.
    pricing.is_allowed_target_url(url)
    # The operator's allowlist still decides, as it did before the cost note ran.
    net["dns"]["listed.test"] = ["169.254.169.254", "127.0.0.1"]
    target = JRAutoRAGTarget(target_id="t", base_url=url, request_timeout=5.0)
    # The test network refuses 169.254.169.254, so reaching it shows the guard left the name alone.
    with pytest.raises(httpx.ConnectError, match="never dialed"):
        asyncio.run(target.health())
    assert "169.254.169.254" in net["dialed"]
