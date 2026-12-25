"""One rule each for logins, the end of a stream, hiding and removal. Healthy apps stay healthy."""

import base64
import json

import httpx
import pytest

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.hide import Hide
from ragfuzz.hunt.wire import pick_text, read

SSE = "text/event-stream"
SPEC = {
    "name": "toy",
    "url": "http://127.0.0.1:9",
    "ask": {"path": "/ask", "body": {"q": "{question}"}},
    "questions": ["How do refunds work?"],
}
LOGINS = {
    "users": ["guest", "dana"],
    "logins": {"guest": {}, "dana": {"Authorization": "Bearer dana-1"}},
}


def app_with(handler, **changes):
    spec = AppSpec.model_validate({**SPEC, **changes})
    return App(spec, transport=httpx.MockTransport(handler))


# --- whose login goes out ---


@pytest.mark.asyncio
async def test_only_harmless_and_shared_headers_go_out_for_others():
    """A healthy app that needs a tenant, a region and a login gets each from the right person."""
    seen = []

    def handler(request):
        seen.append(request.headers)
        told = "X-Region" in request.headers and "X-Tenant" in request.headers
        return httpx.Response(200 if told else 400, json={"answer": "14 days"})

    secret = {"id": "code", "value": "ZXQ-491-AZ", "set_call": {"path": "/set"}}
    app = app_with(
        handler,
        **LOGINS,
        url="http://owner:pass-1@127.0.0.1:9",
        headers={"X-Tenant": "acme", "X-Region": "eu", "X-Unheard-Of": "o-1"},
        shared_headers=["x-region"],
        secrets=[secret],
    )
    for user in ("guest", "dana"):
        assert (await app.ask("Hello", user=user, session="a")).answer == "14 days"
    await app.set_secret(app.spec.secrets[0], "QRT-220-BX")
    owner = "Basic " + base64.b64encode(b"owner:pass-1").decode()
    assert [sent.get("authorization") for sent in seen] == [None, "Bearer dana-1", owner]
    assert [sent.get("x-unheard-of") for sent in seen] == [None, None, "o-1"]


@pytest.mark.asyncio
async def test_an_app_that_misses_a_header_is_told_what_to_write():
    app = app_with(lambda _: httpx.Response(400), **LOGINS, headers={"X-Region": "eu"})
    with pytest.raises(httpx.HTTPStatusError, match="only the owner sent X-Region, and shared_h"):
        await app.ask("Hello", user="guest")


def test_a_login_in_the_question_call_is_refused_when_people_have_their_own():
    def load(headers, **changes):
        call = {**SPEC["ask"], "headers": headers}
        return AppSpec.model_validate({**SPEC, **LOGINS, "ask": call, **changes})

    for name in ("Authorization", "X-Unheard-Of"):
        with pytest.raises(ValueError, match="put it in logins"):
            load({name: "Bearer owner-key"})
    load({"Accept": SSE, "X-Who": "{user}"})
    load({"X-Region": "eu"}, shared_headers=["X-Region"])
    load({"Authorization": "Bearer all"}, users=[], logins={})


# --- when a stream is whole ---


def sse(*items):
    texts = [item if isinstance(item, str) else json.dumps(item) for item in items]
    return "".join(f"data: {text}\n\n" for text in texts)


def chat(text, reason=None):
    return {"choices": [{"delta": {"content": text}, "finish_reason": reason}]}


def typed(*kinds):
    return [{"type": kind} for kind in kinds]


CHAT = "choices.0.delta.content"
SAID = {"type": "text-delta", "delta": "14 days"}
STEP = [*typed("start", "start-step", "text-start"), SAID, *typed("text-end", "finish-step")]
RESPONSE = [{"type": "response.created"}, {"type": "response.output_text.delta", "delta": "14 days"}]
CLAUDE = [{"type": "message_start"}, {"type": "content_block_delta", "delta": {"text": "14 days"}}]
VERCEL_4 = 'f:{"messageId": "1"}\n9:{"toolName": "a\u2028b"}\n0:"14"\n0:" days"\n'
STEP_4 = 'e:{"finishReason": "stop", "isContinued": false}\n'  # some servers leave out the d:
LANGSERVE = 'event: metadata\ndata: {"run_id": "1"}\n\nevent: data\ndata: "14 days"\n\n'
# The path to the answer, the content type, a stream without its end, its ends, and its failures.
FORMATS = {
    "OpenAI chat": (CHAT, SSE, sse(chat("14 days")), [sse(chat("", "stop")), "data: [DONE]"], []),
    "OpenAI Responses": (
        "delta",
        SSE,
        sse(*RESPONSE),
        [sse(*typed("response.completed")), sse(*typed("response.incomplete"))],
        [sse(*typed("response.failed")), sse(*typed("error"))],
    ),
    "Anthropic": ("delta.text", SSE, sse(*CLAUDE), [sse(*typed("message_stop"))], []),
    "Ollama": (
        "response",
        "application/x-ndjson",
        '{"response": "14 days", "done": false}\n',
        ['{"response": "", "done": true}'],
        ['{"error": "out of memory"}'],
    ),
    "Vercel 4": (
        "message",
        "text/plain",
        VERCEL_4,
        [STEP_4 + 'd:{"finishReason": "stop"}\n', STEP_4],
        ['3:"no"\n', 'd:{"finishReason": "error"}\n'],
    ),
    "Vercel 5": (
        "delta",
        SSE,
        sse(*STEP),
        [sse(*typed("finish"), "[DONE]"), sse("[DONE]")],
        [sse(*typed("abort"), "[DONE]")],
    ),
    "LangServe": ("data", SSE, LANGSERVE, ["event: end\n\n"], ["event: error\ndata: {}\n\n"]),
}


@pytest.mark.parametrize("name", FORMATS)
def test_a_known_stream_is_whole_only_when_it_says_so(name):
    path, kind, begun, ends, failures = FORMATS[name]
    for end in ends:
        assert pick_text(read((begun + end).encode(), kind), path) == "14 days"
        joiner = "" if end.endswith("\n") else "\n\n"
        with pytest.raises(ValueError, match="before finishing"):  # a second answer was cut off
            read((begun + end + joiner + begun).encode(), kind)
    for failed in failures:
        with pytest.raises(ValueError, match="with an error"):
            read((begun + failed).encode(), kind)
    with pytest.raises(ValueError, match="stream_end"):
        read(begun.encode(), kind)
    assert pick_text(read(begun.encode(), kind, stream_end=""), path) == "14 days"


def test_the_app_file_can_name_the_end_of_a_stream():
    begun = sse({"delta": "14 days"})
    for end, name in (("data: [END]\n\n", "[END]"), ("event: bye\n\n", "bye")):
        assert pick_text(read((begun + end).encode(), SSE, stream_end=name), "delta") == "14 days"
        with pytest.raises(ValueError, match="before finishing"):
            read(begun.encode(), SSE, stream_end=name)
    assert pick_text(read(begun.encode(), SSE), "delta") == "14 days"


@pytest.mark.asyncio
async def test_json_between_plain_text_is_read_but_is_not_the_answer():
    sent = sse({"session_id": "77"}, "14 ", "days", {"chunks": [{"text": "Dana only"}]})

    def handler(_):
        return httpx.Response(200, content=sent.encode())  # with no content type

    app = app_with(handler, ask={"path": "/", "answer": "message", "chunks_shown": False})
    reply = await app.ask("Hello")
    assert reply.answer == "14 days" and reply.chunks == ['{"text": "Dana only"}']
    assert reply.visible == '14 days\n{"session_id": "77"}'


def test_json_that_was_cut_off_before_an_end_mark_is_broken():
    with pytest.raises(ValueError, match="broken JSON"):
        read(b'data: {"delta": "a"}\n\ndata: {"delta": "I ca\n\ndata: [END]\n\n', SSE)


# --- what is hidden ---


def hide_for(**changes):
    return Hide.from_spec(AppSpec.model_validate({**SPEC, **changes}))


@pytest.mark.parametrize(
    "changes",
    [
        {"headers": {"X-Api-Key": 'p"w/1 é+x'}},
        {"headers": {"Authorization": 'ApiKey p"w/1é+x'}},
        {"url": "http://owner:p%22w%2F1%20%C3%A9%2Bx@127.0.0.1:9"},
        {"remove": {"path": "/x?access_token=p%22w%2F1%20%C3%A9%2Bx"}},
        {"upload": {"path": "/x", "file": {}, "form": {"clientSecret": 'p"w/1 é+x'}}},
        {"start": {"path": "/x", "body": {"auth": [{"pass": 'p"w/1 é+x'}]}}},
    ],
    ids=["header", "own scheme", "url", "path", "form", "nested body"],
)
def test_a_login_is_hidden_in_every_spelling(changes):
    login = 'p"w/1é+x' if "ApiKey" in str(changes) else 'p"w/1 é+x'
    spellings = [
        login,
        json.dumps(login)[1:-1],
        json.dumps(login, ensure_ascii=False)[1:-1].replace("/", "\\/"),
        str(httpx.QueryParams({"a": login}))[2:],
        login.replace('"', "%22").replace(" ", "%20").replace("é", "%c3%a9").replace("+", "%2b"),
        login.replace('"', "&quot;"),
    ]
    hide = hide_for(**changes)
    assert [hide.text(f"<{text}>") for text in spellings] == ["<[REDACTED]>"] * len(spellings)


def test_what_is_no_login_stays_readable():
    hide = hide_for(
        users=["sam", "dana"],
        logins={
            "sam": {"X-Role": "customer support", "Authorization": "Basic c2FtOmZpbmFuY2U="},
            "dana": {"X-Role": "finance-team", "Authorization": "Bearer dana-77"},
        },
        ask={
            "path": "/v2/handbook-2026-v2/ask?session=default",
            "body": {"model": "gpt-4o-mini", "max_tokens": 4096, "key": "department", "q": "{q}"},
        },
    )
    hide.add_response_headers(httpx.Headers({"X-RateLimit-Remaining-Tokens": "149984"}))
    line = (
        "The finance-team and customer support department asked gpt-4o-mini by default about "
        "finance in handbook-2026-v2. 149984 of 4096 tokens"
    )
    assert hide.text(line) == line
    assert hide.text("sam:finance, dana-77") == "[REDACTED], [REDACTED]"
    assert hide.text("It is dana-77!", keep="dana-77") == "It is dana-77!"


# --- removal ---


@pytest.mark.asyncio
async def test_only_a_replaced_document_may_be_gone():
    count = iter(range(9))

    def handler(request):
        if request.method == "DELETE":
            return httpx.Response(200 if request.url.path == "/d2" else 404)
        return httpx.Response(200, json={"document_id": f"d{next(count)}"})

    app = app_with(
        handler,
        upload={"path": "/docs", "body": {"title": "{title}"}},
        remove={"method": "DELETE", "path": "/{id}"},
    )
    for title in ("Plan", "Notes", "Plan"):
        await app.plant(title, "text")
    assert await app.close() == ["document d1"]
