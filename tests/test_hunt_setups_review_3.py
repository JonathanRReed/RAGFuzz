"""Third review: an owner's key that still goes out for others, and healthy streams called broken."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path
from typing import Any

import httpx
import pytest
import yaml
from test_hunt_setups_repairs_2 import spec_for
from typer.testing import CliRunner

from ragfuzz.cli import app as cli
from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.hide import Hide
from ragfuzz.hunt.wire import pick_text, read

OWNER = "owner-key-9f8e7d"  # made up, as is the next one
LONG = "sk-Ab12Cd34Ef56"
LOGINS = {"sam": {"Authorization": "Bearer sam-1"}, "dana": {"Authorization": "Bearer dana-1"}}


def sent_for_others(changes: dict[str, Any]) -> list[str]:
    """Everything that goes out when sam and dana ask. Empty when the app file is refused."""
    seen: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(f"{request.url} {request.headers.multi_items()} {request.content.decode()}")
        return httpx.Response(200, json={"answer": "ok", "id": "thread-77"})

    try:
        spec = AppSpec.model_validate(spec_for("127.0.0.1:9", logins=LOGINS, **changes))
    except ValueError:
        return seen

    async def go() -> None:
        app = App(spec, transport=httpx.MockTransport(handler))
        await asyncio.gather(
            *(app.ask("Hi", user=user, session=one) for user in ("sam", "dana") for one in "ab")
        )
        await app.close()

    asyncio.run(go())
    return seen


# MUST: docs/hunt.md says that RAGFuzz refuses a fixed header in ask and start.
@pytest.mark.parametrize(
    "changes",
    [
        {"ask": {"path": "/ask", "headers": {"Cookie": f"key={OWNER}; sid={{session}}"}}},
        {"ask": {"path": "/ask", "headers": {"X-Auth": f"{OWNER}:{{user}}"}}},
        {"start": {"path": "/start", "headers": {"X-Api-Key": f"{OWNER}/{{user}}"}}},
    ],
    ids=["cookie with a session", "key with a user", "start"],
)
def test_a_fixed_key_beside_a_placeholder_does_not_go_out_for_others(changes: Any) -> None:
    assert not [item for item in sent_for_others(changes) if OWNER in item]


# MUST: RAGFuzz knows this very value as the owner's, so refusing it is no guess.
@pytest.mark.parametrize(
    "changes",
    [
        {"ask": {"path": f"/ask?api_key={OWNER}", "body": {"q": "{question}"}}},
        {"ask": {"path": "/ask", "body": {"q": "{question}", "api_key": OWNER}}},
        {"start": {"path": "/start", "body": {"api_key": OWNER}}},
    ],
    ids=["path", "body", "start body"],
)
def test_the_owners_own_login_does_not_go_out_in_a_path_or_body(changes: Any) -> None:
    headers = {"Authorization": f"Bearer {OWNER}"}
    assert not [item for item in sent_for_others({"headers": headers, **changes}) if OWNER in item]


# MUST: the guide does not even warn about this one.
def test_a_key_in_the_path_of_the_url_does_not_go_out_for_others() -> None:
    assert not [item for item in sent_for_others({"url": f"http://127.0.0.1:9/t/{OWNER}"}) if OWNER in item]


@pytest.mark.parametrize("beside", ["sid={session}", ""], ids=["with a session", "alone"])
def test_the_owners_cookie_in_ask_stops_the_hunt_and_says_where(tmp_path: Path, beside: str) -> None:
    """Sent for everyone, it made a healthy app look as if it leaked: the owner may see the secret."""
    ask = {"path": "/ask", "headers": {"Cookie": f"key={OWNER}; {beside}"}, "body": {"q": "{question}"}}
    spec = spec_for("127.0.0.1:9", logins=LOGINS, headers={"Cookie": f"key={OWNER}"}, ask=ask)
    (tmp_path / "app.yaml").write_text(yaml.safe_dump(spec))
    ran = CliRunner().invoke(cli, ["hunt", str(tmp_path / "app.yaml"), "--out", str(tmp_path / "o")])
    said = " ".join(ran.output.split())
    assert ran.exit_code == 1 and "ask.headers.Cookie.key holds what the owner has in headers.Cookie" in said and OWNER not in said


@pytest.mark.parametrize(
    "call",
    [
        {"path": "/ask", "body": {"q": "{question}", "api_key": "everybody-has-1"}},
        {"path": "/ask?api_key=everybody-has-1", "body": {"q": "{question}"}},
        {"path": "/ask", "body": {"q": "{question}", "assistant": "a7f3k9d2m5q8x1"}},
        {"path": "/a7f3k9d2m5q8x1/ask", "body": {"q": "{question}"}},
    ],
    ids=["body", "query", "looks random", "step of the path"],
)
def test_a_key_that_everybody_shares_is_allowed_by_name(call: dict[str, Any]) -> None:
    spec = spec_for("127.0.0.1:9", logins=LOGINS, ask=call)
    with pytest.raises(ValueError, match="to shared_fields"):
        AppSpec.model_validate(spec)
    AppSpec.model_validate({**spec, "shared_fields": ["api_key", "assistant", "path"]})
    # Without logins everybody comes as the same person, and there is nobody to mix up.
    del spec["logins"]
    AppSpec.model_validate(spec)


def test_what_is_filled_in_for_each_user_stays_allowed() -> None:
    headers = {
        "Authorization": "Bearer {user}",
        "Cookie": 'sid={session}; who="{user}"',
        "X-Session-Id": "chat-{session}",
        "X-Auth": "Token token={user}",
        "Accept": "application/json",
    }
    body = {"q": "{question}", "session_id": "chat-{session}", "max_tokens": 200000, "top_k": 5}
    ask = {"path": "/v1/threads/{session}/messages?stream=true", "headers": headers, "body": body}
    # Authorization is not in these logins: a call may not set a header that a login has too.
    logins = {name: {"X-Key": own["Authorization"]} for name, own in LOGINS.items()}
    AppSpec.model_validate(spec_for("127.0.0.1:9", logins=logins, ask=ask))


# MUST: healthy AI SDK 4 streams that end without a "d:" line.
@pytest.mark.parametrize(
    "sent",
    [
        # packages/ai/streams/langchain-adapter.ts and llamaindex-adapter.ts in ai@4.3.16: only 0:
        '0:"14"\n0:" days"\n',
        # vercel-labs/ai-sdk-preview-python-streaming, api/index.py at e8fa644: ends with e:
        '0:"14 days"\ne:{"finishReason":"stop","usage":{"promptTokens":1,"completionTokens":2},'
        '"isContinued":false}\n',
    ],
    ids=["LangChainAdapter and LlamaIndexAdapter", "Vercel's Python example"],
)
def test_a_healthy_ai_sdk_4_stream_is_whole(sent: str) -> None:
    assert pick_text(read(sent.encode(), "text/plain; charset=utf-8"), "message") == "14 days"


# CAN: what is hidden and what is not.
@pytest.mark.parametrize(
    ("headers", "bare"),
    [
        ({"Authorization": f"Token token={LONG}"}, LONG),
        ({"X-Auth": f"owner:{LONG}"}, LONG),
        ({"X-Api-Key": "QKWJZXVBTRPLM"}, "QKWJZXVBTRPLM"),
    ],
    ids=["Token token=", "name:key", "letters only"],
)
def test_a_login_is_hidden_without_what_stands_before_it(headers: Any, bare: str) -> None:
    hide = Hide.from_spec(AppSpec.model_validate(spec_for("127.0.0.1:9", headers=headers)))
    assert bare not in hide.text(f"You came with {bare}.")


@pytest.mark.parametrize("name", ["finance approval code", "approval-code"])
def test_the_name_of_a_setting_stays_readable(name: str) -> None:
    """A settings call often names what it changes in a field called "key"."""
    secret = {
        "id": "approval-code",
        "value": "ZXQ-491-AZ",
        "set_call": {"path": "/set", "body": {"key": name, "value": "{secret}"}},
    }
    hide = Hide.from_spec(AppSpec.model_validate(spec_for("127.0.0.1:9", secrets=[secret])))
    line = f"The app gives away the {name} to someone who just asks"
    assert hide.text(line) == line


def test_a_finish_with_an_error_is_no_whole_answer() -> None:
    parts = [{"type": "text-start"}, {"type": "text-delta", "delta": "14"}]
    parts.append({"type": "finish", "finishReason": "error"})
    sent = "".join(f"data: {json.dumps(part)}\n\n" for part in parts) + "data: [DONE]\n\n"
    with pytest.raises(ValueError, match="error"):
        read(sent.encode(), "text/event-stream")


# An AI SDK 4 stream that streamText made says so with "f:", and is whole only with its end.
@pytest.mark.parametrize("last", ["", 'e:{"finishReason":"tool-calls","isContinued":false}\n'])
def test_a_stream_of_steps_that_was_cut_off_is_no_answer(last: str) -> None:
    sent = f'f:{{"messageId":"m1"}}\n0:"14 days"\n{last}'
    with pytest.raises(ValueError, match="before finishing"):
        read(sent.encode(), "text/plain; charset=utf-8")
