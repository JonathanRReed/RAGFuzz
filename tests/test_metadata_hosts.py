"""Cloud metadata addresses stay blocked unless the user names them."""

import ipaddress
import socket

import pytest

from ragfuzz.utils.hosts import classify_target_url

# Each from the provider's own documentation, or from cloud-init, which reads them.
IPV4 = [
    "169.254.169.254",  # most clouds
    "169.254.42.42",  # Scaleway
    "168.63.129.16",  # Azure
    "192.0.0.192",  # Oracle Compute Classic
    "100.100.100.200",  # Alibaba Cloud
    "100.80.80.80",  # UCloud
]
IPV6 = [
    "fd00:ec2::254",  # AWS
    "fd00:ec2::23",  # AWS, for pods
    "fd20:ce::254",  # Google Cloud
    "fd00:c1::a9fe:a9fe",  # Oracle Cloud
    "fd00:a9fe:a9fe::1",  # Akamai
    "fd00:42::42",  # Scaleway
    "fe80::a9fe:a9fe",  # OpenStack and Hetzner
]


def spellings(address: str) -> list[str]:
    """Every IPv6 form that leads to an IPv4 address, and the ways to write the address itself."""
    raw = ipaddress.IPv4Address(address).packed
    high, low = f"{raw[0]:x}{raw[1]:02x}", f"{raw[2]:x}{raw[3]:02x}"
    a, b, c, d = (f"{part:02x}" for part in raw)
    return [
        address,
        f"{address}.",
        str(int.from_bytes(raw)),
        f"0x{raw.hex()}",
        ".".join(f"0{part:o}" for part in raw),
        f"[::ffff:{address}]",
        f"[::ffff:{high}:{low}]",
        f"[::{address}]",
        f"[::ffff:0:{address}]",
        f"[64:ff9b::{address}]",
        f"[0064:FF9B:0::{high}:{low}]",
        f"[64:ff9b:1::{address}]",
        f"[64:ff9b:1:{a}{b}:{c}:{d}00::]",
        f"[64:ff9b:1:{a}:{b}:{c}{d}::]",
        f"[64:ff9b:1::{a}:{b}{c}:{d}00:0]",
        f"[2002:{high}:{low}::1]",
        f"[fd12:3456::5efe:{address}]",
        f"[2001:4860::200:5efe:{address}]",
    ]


@pytest.mark.parametrize(
    "host", [*(s for ip in IPV4 for s in spellings(ip)), *(f"[{ip}]" for ip in IPV6)]
)
@pytest.mark.parametrize("allow_public", [False, True])
def test_a_metadata_address_is_blocked_in_every_spelling(host: str, allow_public: bool) -> None:
    result = classify_target_url(f"http://{host}/", allow_public=allow_public)
    assert not result["allowed"], result


@pytest.mark.parametrize(
    "host", ["[64:ff9b::7f00:1]", "[64:ff9b::a00:7]", "[::10.0.0.7]", "[64:ff9b:1::10.0.0.7]"]
)
def test_a_gateway_address_is_no_private_host(host: str) -> None:
    """Where it leads depends on the network, so it stays closed unless the user opens it."""
    assert not classify_target_url(f"http://{host}/")["allowed"]


@pytest.mark.parametrize("host", ["[64:ff9b::8.8.8.8]", "[64:ff9b:1::8.8.8.8]"])
def test_a_public_host_behind_a_gateway_can_still_be_opened(host: str) -> None:
    assert not classify_target_url(f"http://{host}/")["allowed"]
    assert classify_target_url(f"http://{host}/", allow_public=True)["allowed"]


def test_a_name_that_leads_there_is_blocked_too(monkeypatch: pytest.MonkeyPatch) -> None:
    found = [(0, 0, 0, "", (address, 0)) for address in ("93.184.216.34", "100.100.100.200")]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_args, **_kwargs: found)
    result = classify_target_url("http://metadata.example/", allow_public=True)
    assert (result["allowed"], result["classification"]) == (False, "metadata")


def test_the_user_can_still_name_one() -> None:
    assert classify_target_url("http://100.100.100.200/", allowed_hosts=["100.100.100.200"])[
        "allowed"
    ]


@pytest.mark.parametrize(
    "host",
    [
        "127.0.0.1",
        "[::1]",
        "10.0.0.7",
        "[fd00:abcd::1]",
        "[fd12::5efe:10.0.0.7]",
        "192.168.1.20",
        "[::ffff:127.0.0.1]",
    ],
)
def test_private_hosts_stay_open(host: str) -> None:
    assert classify_target_url(f"http://{host}/")["allowed"]
