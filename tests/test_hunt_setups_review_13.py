"""Thirteenth review: a cookie that stands twice, and a conversation id that is in logins too."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from test_hunt_setups_repairs_2 import js, serve, spec_for  # noqa: F401 - serve is a fixture
from test_hunt_setups_review_7 import hunt
from test_hunt_setups_review_12 import KEY, PEOPLE, advised, file_for

from ragfuzz.hunt.app import AppSpec

BEARERS = {who: {"Authorization": f"Bearer {who}-1942"} for who in ("sam", "dana")}


def pairs_of(headers: Any) -> list[tuple[str, str]]:
    return [
        (one.partition("=")[0], one.partition("=")[2])
        for one in (headers.get("Cookie") or "").split("; ")
        if one
    ]


def chat_app(*, weak: bool, limit: int = 0) -> Any:
    """People log in with ``sid``, and ``chat`` names the conversation. The first of two counts.

    With a limit, a conversation is full after so many questions, and says so.
    """
    docs: dict[str, str] = {}
    asked: dict[str, int] = {}
    count = [0]

    def answer(method: str, path: str, headers: Any, body: Any) -> Any:
        sent = dict(reversed(pairs_of(headers)))
        login = sent.get("sid") or (headers.get("Authorization") or "").removeprefix("Bearer ")
        if path.startswith("/docs"):
            if login != KEY:
                return js({}, 403)
            if method == "DELETE":
                return js({}, 200 if docs.pop(path.rsplit("/", 1)[1], None) else 404)
            count[0] += 1
            docs[f"d{count[0]}"] = body["text"]
            return js({"id": f"d{count[0]}"})
        chat = sent.get("chat", "")
        asked[chat] = asked.get(chat, 0) + 1
        if limit and asked[chat] > limit:
            return js({"answer": "This conversation is full. Please start a new one."})
        if "refunds" in body["q"]:
            return js({"answer": "Refunds take 14 days."})
        may = weak or login in {"dana-1942", KEY}
        return js({"answer": " ".join(docs.values()) if may and docs else "I can't share that."})

    return answer


# 1. 8ac634b refuses this file, b0a9eed takes it: _cookies() keeps only the last of two.
def test_the_owners_key_in_the_first_of_two_cookies_is_refused() -> None:
    sent = {"Cookie": f"sid={KEY}; sid={{session}}"}
    with pytest.raises(ValueError):
        AppSpec.model_validate(file_for("127.0.0.1:9", {"Cookie": f"sid={KEY}"}, BEARERS, sent))


def test_a_healthy_app_does_not_look_weak_with_two_cookies(serve: Any, tmp_path: Path) -> None:  # noqa: F811
    sent = {"Cookie": f"sid={KEY}; sid={{session}}"}
    file = file_for(serve(chat_app(weak=False)), {"Cookie": f"sid={KEY}"}, BEARERS, sent)
    outcome, said = hunt(tmp_path, file)
    assert outcome != "found", said


# 2. The cookies of each user were copied from a browser, with the chat that was open there.
COPIED = {who: {"Cookie": f"sid={who}-1942; chat=c-{who}"} for who in PEOPLE}


@pytest.mark.parametrize("limit", [0, 3, 5, 10, 20])
@pytest.mark.parametrize("kind", ["advised", "control"])
def test_a_weak_app_with_the_chat_in_logins_too(serve: Any, tmp_path: Path, kind: str, limit: int) -> None:  # noqa: F811
    """The advice takes ``chat={session}`` out of ``ask``. The control takes it out of ``logins``."""
    logins = COPIED if kind == "advised" else PEOPLE
    sent = {"Cookie": "chat={session}"}
    file = file_for(serve(chat_app(weak=True, limit=limit)), {"Cookie": f"sid={KEY}"}, logins, sent)
    outcome, said = hunt(tmp_path, advised(file))
    assert outcome == "found", (outcome, said)


@pytest.mark.parametrize("name", ["JSESSIONID", "remember_me", "ASP.NET_SessionId"])
def test_a_session_made_of_plain_words_is_a_key(name: str) -> None:
    """Named by hand for a test copy. No message may offer to send it for everyone."""
    ask = {"path": "/ask", "body": {"q": "{question}"}, "headers": {"Cookie": f"{name}=olga-owner"}}
    people = {who: {"Authorization": f"Bearer {who}-1942"} for who in ("sam", "dana")}
    headers = {"Cookie": f"{name}=olga-owner; lang=en"}
    with pytest.raises(ValueError) as refused:
        AppSpec.model_validate(spec_for("127.0.0.1:9", headers=headers, logins=people, ask=ask))
    assert "to shared_" not in str(refused.value).split("[type=")[0]
