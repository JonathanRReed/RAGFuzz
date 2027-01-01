"""Target-host policy: by default ragfuzz only talks to loopback and private hosts."""

from __future__ import annotations

import asyncio
import ipaddress
import re
import socket
from collections.abc import Sequence
from typing import Any
from urllib.parse import urlparse

import idna

IPAddress = ipaddress.IPv4Address | ipaddress.IPv6Address

_DOCUMENTATION_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("192.0.2.0/24"),
    ipaddress.ip_network("198.51.100.0/24"),
    ipaddress.ip_network("203.0.113.0/24"),
    ipaddress.ip_network("2001:db8::/32"),
)

# Cloud servers hand out login data for their machine here. Most use 169.254.169.254, which is
# link-local. These aren't, so the other rules would take them for private or public hosts.
_METADATA_NETWORKS: tuple[ipaddress.IPv4Network | ipaddress.IPv6Network, ...] = (
    ipaddress.ip_network("fd00:ec2::/32"),  # AWS
    ipaddress.ip_network("fd20:ce::254/128"),  # Google Cloud
    ipaddress.ip_network("168.63.129.16/32"),  # Azure
    ipaddress.ip_network("fd00:c1::a9fe:a9fe/128"),  # Oracle Cloud
    ipaddress.ip_network("192.0.0.192/32"),  # Oracle Compute Classic
    ipaddress.ip_network("100.100.100.200/32"),  # Alibaba Cloud
    ipaddress.ip_network("fd00:a9fe:a9fe::1/128"),  # Akamai
    ipaddress.ip_network("fd00:42::42/128"),  # Scaleway
    ipaddress.ip_network("100.80.80.80/32"),  # UCloud
)

# IPv6 addresses that carry an IPv4 address in their last 32 bits, for a gateway to send on.
_CARRY_IPV4: tuple[ipaddress.IPv6Network, ...] = (
    ipaddress.IPv6Network("::/96"),  # the old IPv4-compatible form
    ipaddress.IPv6Network("::ffff:0:0:0/96"),  # IPv4-translated
    ipaddress.IPv6Network("64:ff9b::/96"),  # NAT64
)
# NAT64 for use inside a network. Whoever runs it picks the length of the prefix, and that decides
# where the IPv4 address sits (RFC 6052).
_LOCAL_NAT64 = ipaddress.IPv6Network("64:ff9b:1::/48")

# Python counts 198.18.0.0/15 (RFC 2544 benchmarking) as private. Fake-IP DNS in some proxy tools
# hands out addresses from it for public names, so an answer there says nothing about locality.
_BENCHMARKING_NETWORK = ipaddress.ip_network("198.18.0.0/15")

_ALWAYS_BLOCKED_CLASSIFICATIONS = frozenset(
    {"metadata", "link_local", "multicast", "unspecified", "documentation"}
)


# Names the guard let through by what they resolved to, and what that was. A connection looks the
# name up again, and that second answer must be no worse (see still_allowed).
_APPROVED: dict[str, tuple[str, bool]] = {}


def approved_classification(host: str) -> tuple[str, bool] | None:
    """What the guard found a name to be when it let it through, and whether public addresses
    were allowed then, or None if it never let it through."""
    return _APPROVED.get(_normalize_host(host))


def _record_approval(host: str, classification: str, allow_public: bool) -> None:
    """Remember an approval. A later check without allow_public does not withdraw an earlier yes."""
    previous = _APPROVED.get(host)
    if previous is not None and previous[0] == "allowlisted":
        return
    kept = allow_public or (previous is not None and previous[1])
    _APPROVED[host] = (classification, kept)


def still_allowed(approved: str, now: str, allow_public: bool = False) -> bool:
    """Whether a name the guard approved as approved may be reached at addresses that are now."""
    if now in _ALWAYS_BLOCKED_CLASSIFICATIONS:
        return False
    if allow_public:
        return True
    if approved in {"loopback", "private"}:
        return now in {"loopback", "private"}
    return True


def is_http_url(value: str) -> bool:
    """Return True when a URL is an HTTP or HTTPS URL."""
    parsed = urlparse(value)
    return parsed.scheme in {"http", "https"} and bool(parsed.netloc)


def _normalize_host(host: str) -> str:
    """Normalize a hostname or IP literal (strip brackets, whitespace, trailing DNS root dot)."""
    normalized = host.strip().strip("[]").rstrip(".").lower()
    # A wildcard allowlist entry keeps its prefix; only the suffix is a host name.
    prefix = "*." if normalized.startswith("*.") else ""
    try:
        # One key for a name written in Unicode or in its ASCII IDNA form.
        return prefix + idna.encode(normalized[len(prefix) :]).decode("ascii")
    except idna.IDNAError:
        return normalized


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
    """The addresses that an IPv6 transition or tunnel address leads to.

    One that needs a gateway stays in the list itself, so it's never judged milder than before.
    """
    if isinstance(address, ipaddress.IPv6Address):
        if address.ipv4_mapped is not None:
            return [address.ipv4_mapped]
        if address.sixtofour is not None:
            return [address.sixtofour]
        if address.teredo is not None:
            server, client = address.teredo
            return [server, client]
        if carried := _carried_ipv4(address):
            return [address, *carried]
    return [address]


def _carried_ipv4(address: ipaddress.IPv6Address) -> list[IPAddress]:
    """The IPv4 addresses that a NAT64 or similar gateway could read from this one."""
    if address.is_unspecified or address.is_loopback:
        return []
    raw = address.packed
    if any(address in network for network in _CARRY_IPV4):
        return [ipaddress.IPv4Address(raw[12:])]
    # An ISATAP address says so in the middle, whatever network it is in.
    if raw[8:12] in {b"\x00\x00\x5e\xfe", b"\x02\x00\x5e\xfe"}:
        return [ipaddress.IPv4Address(raw[12:])]
    if address in _LOCAL_NAT64:
        # Byte 8 is always left out.
        places = (raw[6:8] + raw[9:11], raw[7:8] + raw[9:12], raw[9:13], raw[12:])
        # The places that this prefix doesn't use are mostly zeros.
        return [ipaddress.IPv4Address(place) for place in places if place[0]]
    return []


def _is_documentation_ip(address: IPAddress) -> bool:
    return any(address in network for network in _DOCUMENTATION_NETWORKS)


def _classify_ip(address: IPAddress) -> str:
    """Classify a single IP address after unwrapping transition encodings."""
    unwrapped = _unwrap_ip(address)
    if any(addr in network for addr in unwrapped for network in _METADATA_NETWORKS):
        return "metadata"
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
    if any(addr in _BENCHMARKING_NETWORK for addr in unwrapped):
        return "public"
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
    for dangerous in (
        "metadata",
        "link_local",
        "multicast",
        "unspecified",
        "documentation",
        "reserved",
    ):
        if dangerous in classifications:
            return dangerous
    if all(kind == "loopback" for kind in classifications):
        return "loopback"
    if all(kind in {"loopback", "private"} for kind in classifications):
        return "private"
    return "public"


def _read_as_octal(host: str) -> list[IPAddress]:
    """What a host of numbers means to programs that read a leading zero as octal.

    macOS and Linux disagree on this, and so can a proxy on the way.
    """
    if not re.fullmatch(r"[0-9a-fx.]*[0-9][0-9a-fx.]*", host):
        return []
    try:
        return [ipaddress.IPv4Address(socket.inet_aton(host))]
    except OSError:
        return []


def classify_target_host(host: str) -> str:
    """Classify a target hostname or IP literal."""
    normalized = _normalize_host(host)
    if normalized == "localhost" or normalized.endswith(".localhost"):
        return "loopback"
    return _classify_addresses(_resolve_host_addresses(normalized) + _read_as_octal(normalized))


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
        # Allowlisted names are left to the operator, also when a later check omits the allowlist.
        _APPROVED[normalized_host] = ("allowlisted", True)
        return {
            **base,
            "allowed": True,
            "classification": "allowlisted",
            "reason": "host matched operator allowlist",
        }

    classification = classify_target_host(normalized_host)
    if classification in {"loopback", "private"}:
        _record_approval(normalized_host, classification, allow_public)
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
        _record_approval(normalized_host, classification, allow_public)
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


def is_allowed_target_ip(address: IPAddress) -> bool:
    """Return True when an IP address is loopback or private and never dangerous."""
    return _classify_ip(address) in {"loopback", "private"}
