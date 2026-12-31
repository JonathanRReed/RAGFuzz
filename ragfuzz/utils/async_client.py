"""Async HTTP client wrapper for OpenAI-compatible endpoints."""

from __future__ import annotations

import asyncio
import os

import httpx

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


def should_trust_env(value: str | None = None) -> bool:
    """Return whether outbound HTTP should inherit proxy environment settings."""

    raw_value = os.environ.get("RAGFUZZ_HTTP_TRUST_ENV") if value is None else value
    return bool(raw_value and raw_value.strip().lower() in _TRUST_ENV_TRUE_VALUES)


class _GuardedTransport(httpx.AsyncHTTPTransport):
    """Connects to the very address it checked, for names the target-host guard approved.

    Otherwise httpx looks the name up again to connect, and nobody checks that answer.
    """

    async def handle_async_request(self, request: httpx.Request) -> httpx.Response:
        name = request.url.host
        approved = approved_classification(name)
        if approved is None:
            return await super().handle_async_request(request)
        addresses = await _resolve_host_addresses_async(name)
        now = _classify_addresses(addresses)
        if not still_allowed(approved, now):
            raise httpx.ConnectError(
                f"{name} was approved as {approved} but now resolves to {now}", request=request
            )
        failed: httpx.ConnectError | None = None
        for address in addresses:
            pinned = httpx.Request(
                request.method,
                request.url.copy_with(host=str(address)),
                headers=request.headers,
                stream=request.stream,
                extensions={**request.extensions, "sni_hostname": name},
            )
            try:
                return await super().handle_async_request(pinned)
            except httpx.ConnectError as error:
                failed = error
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
        _client = httpx.AsyncClient(
            limits=limits, trust_env=trust_env, transport=_GuardedTransport(limits=limits)
        )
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
