"""Async HTTP client wrapper for OpenAI-compatible endpoints."""

from __future__ import annotations

import asyncio
import os

import httpx

_client: httpx.AsyncClient | None = None
_client_settings: tuple[float, int, bool] | None = None
_client_loop: asyncio.AbstractEventLoop | None = None

_TRUST_ENV_TRUE_VALUES = {"1", "true", "yes", "on"}


def should_trust_env(value: str | None = None) -> bool:
    """Return whether outbound HTTP should inherit proxy environment settings."""

    raw_value = os.environ.get("RAGFUZZ_HTTP_TRUST_ENV") if value is None else value
    return bool(raw_value and raw_value.strip().lower() in _TRUST_ENV_TRUE_VALUES)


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


def get_async_client(
    timeout: float = 300.0,
    max_connections: int = 100,
    *,
    trust_env: bool | None = None,
) -> httpx.AsyncClient:
    """Get or create a shared async HTTP client bound to the current event loop.

    Args:
        timeout: Request timeout in seconds.
        max_connections: Maximum number of concurrent connections.
        trust_env: Whether httpx should inherit proxy environment settings.
            Defaults to ``RAGFUZZ_HTTP_TRUST_ENV`` and otherwise stays local-first.

    Returns:
        A shared httpx.AsyncClient instance.
    """
    global _client
    global _client_settings
    global _client_loop

    resolved_trust_env = should_trust_env() if trust_env is None else trust_env
    settings = (timeout, max_connections, resolved_trust_env)
    current_loop = _current_running_loop()

    loop_changed = (
        _client_loop is not None
        and (_client_loop.is_closed() or (current_loop is not None and _client_loop is not current_loop))
    )
    needs_new = (
        _client is None
        or _client.is_closed
        or _client_settings != settings
        or loop_changed
    )

    if needs_new:
        old_client = _client
        old_loop = _client_loop
        limits = httpx.Limits(max_connections=max_connections, max_keepalive_connections=20)
        _client = httpx.AsyncClient(timeout=timeout, limits=limits, trust_env=resolved_trust_env)
        _client_settings = settings
        _client_loop = current_loop
        _schedule_close(old_client, old_loop, current_loop)

    assert _client is not None
    return _client


async def close_client() -> None:
    """Close the shared async HTTP client."""
    global _client
    global _client_settings
    global _client_loop

    client = _client
    client_loop = _client_loop
    _client = None
    _client_settings = None
    _client_loop = None

    if client is None or client.is_closed:
        return

    current_loop = _current_running_loop()
    if client_loop is None or client_loop is current_loop:
        await client.aclose()
    elif not client_loop.is_closed():
        _schedule_close(client, client_loop, current_loop)
