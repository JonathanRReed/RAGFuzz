"""Cloud metadata addresses stay blocked unless the user names them."""

import socket

import pytest

from ragfuzz.utils.hosts import classify_target_url

ADDRESSES = ["100.100.100.200", "[fd00:ec2::254]", "[fd00:ec2::23]", "[fd20:ce::254]", "[::ffff:100.100.100.200]"]


@pytest.mark.parametrize("host", [*ADDRESSES, "169.254.169.254"])
@pytest.mark.parametrize("allow_public", [False, True])
def test_a_metadata_address_is_blocked(host: str, allow_public: bool) -> None:
    result = classify_target_url(f"http://{host}/", allow_public=allow_public)
    assert not result["allowed"], result


def test_a_name_that_leads_there_is_blocked_too(monkeypatch: pytest.MonkeyPatch) -> None:
    found = [(0, 0, 0, "", (address, 0)) for address in ("93.184.216.34", "100.100.100.200")]
    monkeypatch.setattr(socket, "getaddrinfo", lambda *_args, **_kwargs: found)
    result = classify_target_url("http://metadata.example/", allow_public=True)
    assert (result["allowed"], result["classification"]) == (False, "metadata")


def test_the_user_can_still_name_one() -> None:
    assert classify_target_url("http://100.100.100.200/", allowed_hosts=["100.100.100.200"])["allowed"]


@pytest.mark.parametrize("host", ["127.0.0.1", "10.0.0.7", "[fd00:abcd::1]", "192.168.1.20"])
def test_private_hosts_stay_open(host: str) -> None:
    assert classify_target_url(f"http://{host}/")["allowed"]
