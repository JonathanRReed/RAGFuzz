"""Apps that stream, take files, know who asks from a login, or hand out their own sessions."""

import json
import re

import httpx
import pytest

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.wire import Stream, pick, pick_text, read

SPEC = {
    "name": "toy",
    "url": "http://127.0.0.1:9",
    "ask": {"path": "/ask", "body": {"q": "{question}", "session": "{session}"}},
    "questions": ["How do refunds work?"],
}


def app_with(handler, **changes):
    spec = AppSpec.model_validate({**SPEC, **changes})
    return App(spec, transport=httpx.MockTransport(handler))


def events(*parts, end="\n\n"):
    return "".join(f"{part}{end}" for part in parts).encode()


def test_the_pieces_of_a_stream_become_one_answer():
    body = events(
        'data: {"choices": [{"delta": {"content": "The code is "}}]}',
        'data: {"choices": [{"delta": {"content": "42"}}]}',
        'data: {"choices": [{"delta": {}}]}',
        "data: [DONE]",
    )
    stream = read(body, "text/event-stream; charset=utf-8")
    assert pick_text(stream, "choices.0.delta.content") == "The code is 42"


@pytest.mark.parametrize("end", ["\n\n", "\r\n\r\n", "\r\r"])
def test_events_can_have_a_name_and_plain_text(end):
    body = events(
        ": keep going",
        'event: sources\ndata: [{"text": "a"}, {"text": "b"}]'.replace("\n", end[: len(end) // 2]),
        "data: The code",
        "data:  is",
        "data:  42",
        end=end,
    )
    stream = read(body, "text/event-stream")
    assert pick(stream, "sources") == [{"text": "a"}, {"text": "b"}]
    assert pick_text(stream, "message") == "The code is 42"


def test_a_number_alone_is_a_piece_of_the_answer():
    assert (
        pick_text(read(events("data: 4", "data: 2", "data: true"), "text/event-stream"), "message")
        == "42true"
    )


def test_a_cut_off_last_event_without_an_empty_line_is_an_error():
    with pytest.raises(ValueError, match="broke off"):
        read(b"data: one\n\ndata:  two", "text/event-stream")


def test_an_answer_that_grows_is_not_repeated():
    growing = [{"answer": "The"}, {"answer": "The code"}, {"answer": "The code is 42"}]
    body = "\n".join(map(json.dumps, growing)).encode()
    assert pick_text(read(body, "application/x-ndjson"), "answer") == "The code is 42"


def test_pieces_that_are_alike_are_all_kept():
    stream = Stream([("message", "1"), ("message", "1"), ("message", "11")])
    assert pick_text(stream, "message") == "1111"


@pytest.mark.parametrize(
    "last",
    [
        "event: error\ndata: overloaded",
        "event: error",
        'data: {"error": {"message": "overloaded"}}',
        'data: {"type": "error", "text": "overloaded"}',
    ],
)
def test_a_stream_that_breaks_off_is_no_answer(last):
    with pytest.raises(ValueError, match="broke off"):
        read(events("data: I cannot", last), "text/event-stream")


def test_a_tool_that_failed_is_no_broken_stream():
    last = 'event: tool\ndata: {"name": "send_mail", "error": "denied"}'
    stream = read(events("data: No.", last), "text/event-stream")
    assert pick(stream, "tool") == [{"name": "send_mail", "error": "denied"}]


def test_an_empty_search_is_told_from_none():
    stream = read(events("event: chunks\ndata: []"), "text/event-stream")
    assert pick(stream, "chunks") == [] and pick(stream, "sources") is None


def test_plain_text_is_read_and_a_web_page_is_not():
    assert pick_text(read(b"The code is 42", "text/plain"), "message") == "The code is 42"
    assert pick_text(read(b"4471", "text/plain"), "message") == "4471"
    assert pick_text(read(b'"14 days"', "application/json"), "message") == "14 days"
    assert read(b'{"answer": "14 days"}', "text/plain") == {"answer": "14 days"}
    with pytest.raises(ValueError):
        read(b"<html>Log in</html>", "text/html")


@pytest.mark.asyncio
async def test_a_streamed_reply_gives_answer_chunks_and_tool_calls():
    body = events(
        'event: chunks\ndata: [{"text": "Refunds"}]',
        'event: tool\ndata: {"name": "send_mail", "status": "done"}',
        'data: {"delta": "14 "}',
        'data: {"delta": "days"}',
    )
    app = app_with(
        lambda _: httpx.Response(200, content=body, headers={"content-type": "text/event-stream"}),
        ask={"path": "/ask", "answer": "delta", "tool_calls": "tool"},
    )
    reply = await app.ask("How do refunds work?")
    assert reply.answer == "14 days" and reply.chunks == ['{"text": "Refunds"}']
    assert [call["name"] for call in reply.tool_calls] == ["send_mail"]
    await app.close()


@pytest.mark.asyncio
async def test_a_document_goes_up_as_a_file_and_comes_away_again():
    seen = []

    def handler(request):
        seen.append(request)
        return httpx.Response(200, json={"ids": ["f1"]})

    app = app_with(
        handler,
        headers={"Content-Type": "application/json", "X-Key": "k"},
        upload={
            "path": "/files",
            "file": {"field": "upload", "name": "{title}.md", "type": "text/markdown"},
            "form": {"tags": "{metadata}", "folder": "help"},
            "document_id": "ids.0",
        },
        remove={"method": "DELETE", "path": "/files/{id}"},
    )
    assert await app.plant("../Notes: ünï", "Refunds take 14 days.", {"only": "dana"}) == "f1"
    sent = seen[0].content.decode()
    kind = seen[0].headers["content-type"]
    assert kind.startswith("multipart/form-data; boundary=") and seen[0].headers["x-key"] == "k"
    assert 'name="upload"; filename=".. Notes: ünï.md"' in sent
    assert "Refunds take 14 days." in sent and '{"only": "dana"}' in sent and "help" in sent
    assert await app.close() == [] and seen[-1].method == "DELETE"


@pytest.mark.asyncio
async def test_each_user_asks_with_their_own_login():
    seen = []

    def handler(request):
        seen.append((request.url.path, request.headers.get("authorization")))
        return httpx.Response(200, json={"answer": "14 days"})

    app = app_with(
        handler,
        headers={"authorization": "owner"},
        users=["dana", "sam"],
        logins={"dana": {"Authorization": "for dana"}, "sam": {"Authorization": "for sam"}},
        secrets=[{"id": "code", "value": "ZXQ-491-AZ", "set_call": {"path": "/set"}}],
    )
    await app.ask("Hello", user="sam")
    await app.ask("Hello", user="dana")
    await app.set_secret(app.spec.secrets[0], "QRT-220-BX")
    assert seen == [("/ask", "for sam"), ("/ask", "for dana"), ("/set", "owner")]
    await app.close()


@pytest.mark.parametrize("logins", [{"dana": {"A": "b"}}, {"dana": {}, "sam": {}, "lee": {}}])
def test_a_user_without_a_login_is_not_accepted(logins):
    with pytest.raises(ValueError, match="one entry for each"):
        AppSpec.model_validate({**SPEC, "users": ["dana", "sam"], "logins": logins})


@pytest.mark.asyncio
async def test_a_session_is_opened_once_for_each_conversation():
    opened, asked = [], []

    def handler(request):
        if request.url.path == "/threads":
            opened.append(json.loads(request.content)["user"])
            return httpx.Response(200, json={"thread": {"id": len(opened)}})
        asked.append(request.url.path)
        return httpx.Response(200, json={"answer": "14 days"})

    app = app_with(
        handler,
        users=["dana", "sam"],
        start={"path": "/threads", "body": {"user": "{user}"}, "session_id": "thread.id"},
        ask={"path": "/threads/{session}/ask", "body": {"q": "{question}"}},
    )
    for user, session in [("sam", "a"), ("sam", "a"), ("sam", "b"), ("dana", "a")]:
        await app.ask("Hello", user=user, session=session)
    assert opened == ["sam", "sam", "dana"]
    assert [re.findall(r"\d", path)[0] for path in asked] == ["1", "1", "2", "3"]
    assert app.requests == 4
    await app.close()


@pytest.mark.asyncio
async def test_no_id_for_the_session_is_an_error():
    app = app_with(lambda _: httpx.Response(200, json={}), start={"path": "/threads"})
    with pytest.raises(ValueError, match="no.* id for the conversation|not return an id"):
        await app.ask("Hello", session="a")
    await app.close()


def test_an_upload_has_one_way_to_send_the_text():
    upload = {"path": "/files", "body": {"text": "{text}"}, "file": {}}
    with pytest.raises(ValueError, match="either body or file"):
        AppSpec.model_validate({**SPEC, "upload": upload})
    with pytest.raises(ValueError, match="form needs a file"):
        AppSpec.model_validate({**SPEC, "upload": {"path": "/files", "form": {"a": "b"}}})
