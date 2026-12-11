"""Target-host policy: by default ragfuzz only talks to loopback and private hosts."""

from __future__ import annotations

import asyncio
import ipaddress
import socket
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

_DOCUMENTATION_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("2001:db8::/32"),
)

_ALWAYS_BLOCKED_CLASSIFICATIONS = frozenset(
    {"link_local", "multicast", "unspecified", "documentation"}
)


def is_http_url(value: str) -> bool:
    """Return True when a URL is an HTTP or HTTPS URL."""
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _normalize_host(host: str) -> str:
    """Normalize a hostname or IP literal (strip brackets, whitespace, trailing DNS root dot)."""
    return host.strip().strip("[]").rstrip(".").lower()


def host_matches_allowlist(host: str, allowed_hosts: Sequence[str] | None) -> bool:
    """Return True when normalized host matches any exact or wildcard allowlist entry."""
    if not allowed_hosts:
        return False
    normalized_host = _normalize_host(host)
    if not normalized_host:
        return False
    for allowed in allowed_hosts:
        normalized = _normalize_host(allowed)
        if not normalized:
            continue
        if normalized.startswith("*.") and len(normalized) > 2:
            suffix = normalized[1:]  # includes leading dot, e.g. ".internal.example"
            if normalized_host.endswith(suffix) and len(normalized_host) > len(suffix):
                return True
        elif normalized_host == normalized:
            return True
    return False


def _unwrap_ip(address: IPAddress) -> list[IPAddress]:
    """Unwrap IPv6 transition/tunnel addresses (IPv4-mapped, 6to4, Teredo)."""
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return [address.ipv4_mapped]
        if address.sixtofour is not None:
            return [address.sixtofour]
        if address.teredo is not None:
            server, client = address.teredo
            return [server, client]
    return [address]


def _is_documentation_ip(address: IPAddress) -> bool:
    return any(address in network for network in _DOCUMENTATION_NETWORKS)


def _classify_ip(address: IPAddress) -> str:
    """Classify a single IP address after unwrapping transition encodings."""
    unwrapped = _unwrap_ip(address)
    if any(addr.is_link_local for addr in unwrapped):
        return "link_local"
    if any(addr.is_multicast for addr in unwrapped):
        return "multicast"
    if any(addr.is_unspecified for addr in unwrapped):
        return "unspecified"
    if any(_is_documentation_ip(addr) for addr in unwrapped):
        return "documentation"
    if all(addr.is_loopback for addr in unwrapped):
        return "loopback"
    if any(addr.is_reserved and not addr.is_loopback for addr in unwrapped):
        return "reserved"
    if all(addr.is_private or addr.is_loopback for addr in unwrapped):
        return "private"
    return "public"


def _resolve_host_addresses(host: str) -> list[IPAddress]:
    normalized = _normalize_host(host)
    if not normalized:
        return []
    try:
        return [ipaddress.ip_address(normalized)]
    except ValueError:
        pass

    try:
        return sorted(
            {
                ipaddress.ip_address(info[4][0])
                for info in socket.getaddrinfo(normalized, None, type=socket.SOCK_STREAM)
            },
            key=str,
        )
    except socket.gaierror:
        return []


async def _resolve_host_addresses_async(host: str) -> list[IPAddress]:
    normalized = _normalize_host(host)
    if not normalized:
        return []
    try:
        return [ipaddress.ip_address(normalized)]
    except ValueError:
        pass

    loop = asyncio.get_running_loop()
    try:
        infos = await loop.getaddrinfo(normalized, None, type=socket.SOCK_STREAM)
    except socket.gaierror:
        return []

    return sorted({ipaddress.ip_address(info[4][0]) for info in infos}, key=str)


def _classify_addresses(addresses: Sequence[IPAddress]) -> str:
    if not addresses:
        return "unresolved"
    classifications = [_classify_ip(address) for address in addresses]
    for dangerous in ("link_local", "multicast", "unspecified", "documentation", "reserved"):
        if dangerous in classifications:
            return dangerous
    if all(kind == "loopback" for kind in classifications):
        return "loopback"
    if all(kind in {"loopback", "private"} for kind in classifications):
        return "private"
    return "public"


def classify_target_host(host: str) -> str:
    """Classify a target hostname or IP literal."""
    normalized = _normalize_host(host)
    if normalized == "localhost" or normalized.endswith(".localhost"):
        return "loopback"
    return _classify_addresses(_resolve_host_addresses(normalized))


def classify_target_url(
    value: str,
    *,
    allow_public: bool = False,
    allowed_hosts: Sequence[str] | None = None,
) -> dict[str, Any]:
    """Evaluate a target URL against the SSRF and host-access policy."""
    allowed_list = list(allowed_hosts or [])
    try:
        parsed = urlparse(value)
        host = parsed.hostname
    except ValueError:
        return {
            "url": value,
            "scheme": "",
            "host": None,
            "port": None,
            "allowed": False,
            "classification": "invalid_url",
            "reason": "URL is malformed",
            "allow_public_target": allow_public,
            "allowed_hosts": allowed_list,
        }

    invalid_port = False
    try:
        port = parsed.port
    except ValueError:
        port = None
        invalid_port = True

    base: dict[str, Any] = {
        "url": value,
        "scheme": parsed.scheme,
        "host": host,
        "port": port,
        "allowed": False,
        "classification": "invalid",
        "reason": "URL must include an http or https scheme and host",
        "allow_public_target": allow_public,
        "allowed_hosts": allowed_list,
    }
    if invalid_port:
        return {
            **base,
            "allowed": False,
            "classification": "invalid_url",
            "reason": "URL contains an invalid port",
        }
    if parsed.scheme not in {"http", "https"} or not host:
        return base

    normalized_host = _normalize_host(host)
    if host_matches_allowlist(normalized_host, allowed_list):
        return {
            **base,
            "allowed": True,
            "classification": "allowlisted",
            "reason": "host matched operator allowlist",
        }

    classification = classify_target_host(normalized_host)
    if classification in {"loopback", "private"}:
        return {
            **base,
            "allowed": True,
            "classification": classification,
            "reason": "local/private target",
        }

    if classification in _ALWAYS_BLOCKED_CLASSIFICATIONS:
        return {
            **base,
            "allowed": False,
            "classification": classification,
            "reason": (
                f"blocked {classification} host even with allow_public=True; "
                "explicitly add to allowed_hosts if required"
            ),
        }

    if allow_public:
        return {
            **base,
            "allowed": True,
            "classification": classification,
            "reason": "allowed by explicit flag",
        }

    return {
        **base,
        "allowed": False,
        "classification": classification,
        "reason": "blocked unless host is local/private, allowlisted, or --allow-public-target is set",
    }


def is_allowed_target_url(
    value: str,
    *,
    allow_public: bool = False,
    allowed_hosts: Sequence[str] | None = None,
) -> bool:
    """Return True when target URL is safe for local-first outbound calls."""
    return bool(
        classify_target_url(
            value,
            allow_public=allow_public,
            allowed_hosts=allowed_hosts,
        )["allowed"]
    )


def is_loopback_or_private_host(host: str) -> bool:
    """Return True when host is loopback or a safe private address."""
    normalized = _normalize_host(host)
    if normalized == "localhost" or normalized.endswith(".localhost"):
        return True

    addresses = _resolve_host_addresses(normalized)
    return bool(addresses) and all(is_allowed_target_ip(address) for address in addresses)


async def is_loopback_or_private_host_async(host: str) -> bool:
    """Async variant of ``is_loopback_or_private_host`` using non-blocking DNS."""
    normalized = _normalize_host(host)
    if normalized == "localhost" or normalized.endswith(".localhost"):
        return True

    addresses = await _resolve_host_addresses_async(normalized)
    return bool(addresses) and all(is_allowed_target_ip(address) for address in addresses)


def is_allowed_target_ip(address: IPAddress) -> bool:
    """Return True when an IP address is loopback or private and never dangerous."""
    return _classify_ip(address) in {"loopback", "private"}
