"""An address from the RFC 2544 benchmarking range is not evidence of a local target."""

from __future__ import annotations

import ipaddress
import socket
from collections.abc import Callable
from typing import Any

import pytest

from ragfuzz.utils.hosts import classify_target_url, is_allowed_target_ip, is_allowed_target_url


def _dns(answers: dict[str, str]) -> Callable[..., list[Any]]:
    def resolve(host: Any, *args: Any, **kwargs: Any) -> list[Any]:
        _ = (args, kwargs)
        name = host.decode() if isinstance(host, bytes) else host
        if name not in answers:
            raise socket.gaierror(f"no synthetic answer for {name}")
        return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (answers[name], 0))]

    return resolve


@pytest.fixture
def synthetic_dns(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        socket,
        "getaddrinfo",
        _dns(
            {
                "public-service.test": "198.18.4.20",  # what a fake-IP proxy hands out
                "lab-box.test": "10.1.2.3",
                "nas.test": "192.168.50.7",
                "really-public.test": "8.8.8.8",
            }
        ),
    )


@pytest.mark.usefixtures("synthetic_dns")
def test_a_name_answered_from_the_benchmarking_range_needs_the_public_flag() -> None:
    verdict = classify_target_url("https://public-service.test")
    assert (verdict["classification"], verdict["allowed"]) == ("public", False)
    assert is_allowed_target_url("https://public-service.test", allow_public=True)
    assert is_allowed_target_url("https://public-service.test", allowed_hosts=["public-service.test"])


@pytest.mark.parametrize("literal", ["198.18.0.1", "198.19.255.254"])
def test_benchmarking_literals_need_the_public_flag_or_an_allowlist(literal: str) -> None:
    url = f"http://{literal}:8000"
    assert not is_allowed_target_url(url)
    assert is_allowed_target_url(url, allow_public=True)
    assert is_allowed_target_url(url, allowed_hosts=[literal])
    assert not is_allowed_target_ip(ipaddress.ip_address(literal))  # what hunt checks per connection


@pytest.mark.usefixtures("synthetic_dns")
@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1:8000",
        "http://localhost:8000",
        "http://[::1]:8000",
        "http://10.0.0.8:8000",
        "http://172.16.5.4:8000",
        "http://172.31.255.1:8000",
        "http://192.168.1.5:11434",
        "http://[fd00::5]:8000",
        "http://lab-box.test:8000",
        "http://nas.test:8000",
    ],
)
def test_local_and_private_targets_are_allowed_as_before(url: str) -> None:
    assert is_allowed_target_url(url)


@pytest.mark.usefixtures("synthetic_dns")
@pytest.mark.parametrize(
    ("url", "allowed_with_flag"),
    [
        ("http://really-public.test", True),
        ("http://8.8.8.8", True),
        ("http://198.17.255.255:8000", True),  # just below the range: public, as before
        ("http://198.20.0.1:8000", True),  # just above the range: public, as before
        ("http://169.254.169.254/latest", False),
        ("http://192.0.2.10", False),
    ],
)
def test_public_and_dangerous_targets_are_blocked_as_before(url: str, allowed_with_flag: bool) -> None:
    assert not is_allowed_target_url(url)
    assert is_allowed_target_url(url, allow_public=True) is allowed_with_flag
