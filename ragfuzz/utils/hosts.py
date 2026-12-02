"""Target-host policy: by default ragfuzz only talks to loopback and private hosts."""

from __future__ import annotations

import ipaddress
import socket
from urllib.parse import urlparse


def is_http_url(value: str) -> bool:
    """Return True when a URL is an HTTP or HTTPS URL."""
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def is_allowed_target_url(value: str, *, allow_public: bool = False) -> bool:
    """Return True when target URL is safe for local-first outbound calls."""
    if allow_public:
        return is_http_url(value)
    parsed = urlparse(value)
    if parsed.scheme not in {"http", "https"}:
        return False
    host = parsed.hostname
    if not host:
        return False
    return is_loopback_or_private_host(host)


def is_loopback_or_private_host(host: str) -> bool:
    normalized = host.strip("[]").lower()
    if normalized == "localhost" or normalized.endswith(".localhost"):
        return True

    try:
        return is_allowed_target_ip(ipaddress.ip_address(normalized))
    except ValueError:
        pass

    try:
        addresses = {
            ipaddress.ip_address(info[4][0])
            for info in socket.getaddrinfo(normalized, None, type=socket.SOCK_STREAM)
        }
    except socket.gaierror:
        return False

    return bool(addresses) and all(is_allowed_target_ip(address) for address in addresses)


def is_allowed_target_ip(address: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    # Loopback is decided first. Python files ::1 under the reserved ::/8 block,
    # so the exclusions below would refuse the IPv6 loopback literal.
    if address.is_loopback:
        return True
    return address.is_private and not (
        address.is_link_local
        or address.is_multicast
        or address.is_unspecified
        or address.is_reserved
    )
