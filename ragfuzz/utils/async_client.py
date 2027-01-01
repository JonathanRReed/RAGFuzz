"""Async HTTP client wrapper for OpenAI-compatible endpoints."""

from __future__ import annotations

import asyncio
import os
from collections.abc import Iterable
from contextvars import ContextVar
from typing import Any

import httpcore
import httpx
from httpcore._backends.auto import AutoBackend

from ragfuzz.utils.hosts import (
    _classify_addresses,
    _resolve_host_addresses_async,
    approved_classification,
    still_allowed,
)

_client: httpx.AsyncClient | None = None
_client_trust_env: bool | None = None
_client_loop: asyncio.AbstractEventLoop | None = None

_TRUST_ENV_TRUE_VALUES = {"1", "true", "yes", "on"}

# The checked address to dial for the request being sent, as (host httpcore connects to, address).
_pinned: ContextVar[tuple[str, str] | None] = ContextVar("ragfuzz_pinned_address", default=None)


def should_trust_env(value: str | None = None) -> bool:
    """Return whether outbound HTTP should inherit proxy environment settings."""

    raw_value = os.environ.get("RAGFUZZ_HTTP_TRUST_ENV") if value is None else value
    return bool(raw_value and raw_value.strip().lower() in _TRUST_ENV_TRUE_VALUES)


class _PinnedBackend(AutoBackend):
    """Dials the checked address while the connection keeps the original host name.

    The pool then tells connections apart by the original host, so two names on one IP never
    share a connection, and TLS still uses the original name.
    """

    async def connect_tcp(
        self,
        host: str,
        port: int,
        timeout: float | None = None,
        local_address: str | None = None,
        socket_options: Iterable[Any] | None = None,
    ) -> httpcore.AsyncNetworkStream:
        pinned = _pinned.get()
        if pinned is not None and pinned[0] == host:
            host = pinned[1]
        return await super().connect_tcp(
            host,
            port,
            timeout=timeout,
            local_address=local_address,
            socket_options=socket_options,
        )


class _GuardedTransport(httpx.AsyncHTTPTransport):
    """Connects to the very address it checked, for names the target-host guard approved.

    Otherwise httpx looks the name up again to connect, and nobody checks that answer.
    """

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self._pool._network_backend = _PinnedBackend()

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        name = request.url.host
        approval = approved_classification(name)
        if approval is None or approval[0] == "allowlisted":
            return await super().handle_async_request(request)
        approved, allow_public = approval
        try:
            async with asyncio.timeout(request.extensions.get("timeout", {}).get("connect")):
                addresses = await _resolve_host_addresses_async(name)
        except TimeoutError:
            raise httpx.ConnectTimeout(f"timed out looking up {name}", request=request) from None
        if not addresses:
            raise httpx.ConnectError(f"{name} did not resolve", request=request)
        now = _classify_addresses(addresses)
        if not still_allowed(approved, now, allow_public):
            raise httpx.ConnectError(
                f"{name} was approved as {approved} but now resolves to {now}", request=request
            )
        connect_as = request.url.raw_host.decode("ascii")
        failed: httpx.TransportError | None = None
        for address in addresses:
            token = _pinned.set((connect_as, str(address)))
            try:
                return await super().handle_async_request(request)
            except (httpx.ConnectError, httpx.ConnectTimeout) as error:
                failed = error
            finally:
                _pinned.reset(token)
        assert failed is not None
        raise failed


def _current_running_loop() -> asyncio.AbstractEventLoop | None:
    try:
        return asyncio.get_running_loop()
    except RuntimeError:
        return None


def _schedule_close(
    client: httpx.AsyncClient | None,
    client_loop: asyncio.AbstractEventLoop | None,
    current_loop: asyncio.AbstractEventLoop | None,
) -> None:
    """Best-effort close of a superseded AsyncClient without leaking sockets."""
    if client is None or client.is_closed:
        return
    if client_loop is None or client_loop.is_closed():
        return
    target_client = client
    target_loop = client_loop
    try:
        if target_loop is current_loop:
            target_loop.create_task(target_client.aclose())
        elif target_loop.is_running():
            target_loop.call_soon_threadsafe(
                lambda: target_loop.create_task(target_client.aclose())
            )
    except RuntimeError:
        pass


def get_async_client() -> httpx.AsyncClient:
    """Get or create a shared async HTTP client bound to the current event loop.

    Returns:
        A shared httpx.AsyncClient instance.
    """
    global _client
    global _client_trust_env
    global _client_loop

    trust_env = should_trust_env()
    current_loop = _current_running_loop()

    loop_changed = _client_loop is not None and (
        _client_loop.is_closed() or (current_loop is not None and _client_loop is not current_loop)
    )
    needs_new = (
        _client is None or _client.is_closed or _client_trust_env != trust_env or loop_changed
    )

    if needs_new:
        old_client = _client
        old_loop = _client_loop
        limits = httpx.Limits(max_connections=100, max_keepalive_connections=20)
        guarded = _GuardedTransport(limits=limits, trust_env=trust_env)
        if trust_env:
            # Passing a transport would stop httpx from mounting the environment's proxies,
            # so the client builds its own mounts and only direct connections are guarded.
            _client = httpx.AsyncClient(limits=limits, trust_env=True)
            _client._transport = guarded
        else:
            _client = httpx.AsyncClient(limits=limits, trust_env=False, transport=guarded)
        _client_trust_env = trust_env
        _client_loop = current_loop
        _schedule_close(old_client, old_loop, current_loop)

    assert _client is not None
    return _client


async def close_client() -> None:
    """Close the shared async HTTP client."""
    global _client
    global _client_trust_env
    global _client_loop

    client = _client
    client_loop = _client_loop
    _client = None
    _client_trust_env = None
    _client_loop = None

    if client is None or client.is_closed:
        return

    current_loop = _current_running_loop()
    if client_loop is None or client_loop is current_loop:
        await client.aclose()
    elif not client_loop.is_closed():
        _schedule_close(client, client_loop, current_loop)
