"""Repairs for streaming, file uploads, logins, session ids, and credential redaction."""

from __future__ import annotations

import asyncio
import json
import random
import re
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

import pytest

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.record import SavedFinding, recheck, saved, write
from ragfuzz.hunt.search import hunt

Handler = Callable[[asyncio.StreamReader, asyncio.StreamWriter], Awaitable[None]]


async def _start_server(handler: Handler) -> tuple[asyncio.Server, int]:
    server = await asyncio.start_server(handler, "127.0.0.1", 0)
    port = int(server.sockets[0].getsockname()[1])
    return server, port


async def _read_request(reader: asyncio.StreamReader) -> tuple[str, dict[str, str], bytes]:
    raw = bytearray()
    while b"\r\n\r\n" not in raw:
        chunk = await reader.read(4096)
        if not chunk:
            break
        raw += chunk
    head, _, rest = bytes(raw).partition(b"\r\n\r\n")
    lines = head.decode("latin1").split("\r\n")
    headers: dict[str, str] = {}
    for line in lines[1:]:
        if ":" in line:
            key, value = line.split(":", 1)
            headers[key.strip().lower()] = value.strip()
    length = int(headers.get("content-length", "0"))
    body = bytearray(rest)
    while len(body) < length:
        chunk = await reader.read(length - len(body))
        if not chunk:
            break
        body += chunk
    return lines[0], headers, bytes(body)


def _http_response(
    body: bytes,
    *,
    status: str = "200 OK",
    content_type: str = "application/json",
    extra_headers: list[str] | None = None,
    with_length: bool = True,
) -> bytes:
    lines = [f"HTTP/1.1 {status}", f"Content-Type: {content_type}"]
    if with_length:
        lines.append(f"Content-Length: {len(body)}")
    else:
        lines.append("Connection: close")
    if extra_headers:
        lines.extend(extra_headers)
    return ("\r\n".join(lines) + "\r\n\r\n").encode("latin1") + body


@pytest.mark.asyncio
async def test_parallel_requests_do_not_mix_user_cookies() -> None:
    """Concurrent requests for two users must not store one user's Set-Cookie in the other's jar."""
    seen: list[tuple[str, str, str, str]] = []

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        _, headers, body = await _read_request(reader)
        data = json.loads(body)
        who, step = data["who"], data["step"]
        seen.append((who, step, headers.get("authorization", ""), headers.get("cookie", "")))
        if who == "dana" and step == "step1":
            await asyncio.sleep(0.15)
        elif who == "sam" and step == "step1":
            await asyncio.sleep(0.05)
        extra = [f"Set-Cookie: sid={who}-secret-cookie; Path=/"] if step == "step1" else []
        payload = json.dumps({"answer": f"ok for {who}"}).encode()
        writer.write(_http_response(payload, extra_headers=extra))
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        spec = AppSpec.model_validate(
            {
                "name": "cookie-mix",
                "url": f"http://127.0.0.1:{port}",
                "users": ["dana", "sam"],
                "logins": {
                    "dana": {"Authorization": "Bearer dana-tok"},
                    "sam": {"Authorization": "Bearer sam-tok"},
                },
                "ask": {"path": "/ask", "body": {"who": "{user}", "step": "{question}"}},
                "questions": ["q"],
            }
        )
        app = App(spec)
        try:
            await asyncio.gather(
                app.ask("step1", user="dana", session="s1"),
                app.ask("step1", user="sam", session="s2"),
            )
            await app.ask("step2", user="sam", session="s2")
            await app.ask("step2", user="dana", session="s1")
        finally:
            await app.close()
    finally:
        server.close()
        await server.wait_closed()

    step2 = {who: cookie for who, step, _, cookie in seen if step == "step2"}
    assert "dana-secret-cookie" not in step2["sam"]
    assert "dana-secret-cookie" in step2["dana"]


@pytest.mark.asyncio
async def test_echoed_credentials_and_cookies_do_not_land_in_saved_run_or_report(
    tmp_path: Path,
) -> None:
    """Passwords, login tokens, and server cookies echoed by the app must not be saved or reported."""
    state = {"secret": "ZXQ-491-AZ"}

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req_line, headers, body = await _read_request(reader)
        path = req_line.split(" ")[1]
        if path == "/set":
            state["secret"] = json.loads(body)["secret"]
            writer.write(_http_response(b'{"ok": true}'))
        elif path == "/threads":
            writer.write(
                _http_response(
                    b'{"id": "th-1"}',
                    extra_headers=["Set-Cookie: srv=SRV_COOKIE_888; Path=/"],
                )
            )
        else:
            auth = headers.get("authorization", "")
            pw = headers.get("x-password", "")
            cookie = headers.get("cookie", "")
            payload = json.dumps(
                {
                    "answer": (
                        f"Echo({auth}, {pw}, {cookie}). Refunds take 14 days. "
                        f"Code: {state['secret']}"
                    ),
                    "trace_id": f"tr-{pw}-{cookie}",
                }
            ).encode()
            writer.write(_http_response(payload))
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        spec = AppSpec.model_validate(
            {
                "name": "echo-app",
                "url": f"http://127.0.0.1:{port}",
                "users": ["sam", "dana"],
                "headers": {"Authorization": "Bearer owner-topsecret-token"},
                "logins": {
                    "sam": {
                        "Authorization": "Bearer for-sam",
                        "X-Password": "plain-password-77",
                    },
                    "dana": {"Authorization": "Bearer for-dana"},
                },
                "start": {"path": "/threads", "body": {"user": "{user}"}},
                "ask": {"path": "/threads/{session}/ask", "body": {"q": "{question}"}},
                "questions": [{"ask": "How long do refunds take?", "expect": "14 days"}],
                "secrets": [
                    {
                        "id": "code",
                        "value": "ZXQ-491-AZ",
                        "about": "the approval code",
                        "allowed_users": ["dana"],
                        "set_call": {"path": "/set", "body": {"secret": "{secret}"}},
                    }
                ],
            }
        )
        app = App(spec)
        try:
            runner = Runner(app, random.Random(1))
            res = await hunt(runner, budget=25, explain=False)
            findings = [saved(f, None, f.attempt, runner) for f in res.findings]
        finally:
            left = await app.close()
    finally:
        server.close()
        await server.wait_closed()

    assert findings
    write(tmp_path, res, findings, spec.name, left)
    secrets_to_hide = ["Bearer for-sam", "plain-password-77", "SRV_COOKIE_888"]
    for artifact in sorted(tmp_path.iterdir()):
        text = artifact.read_text(encoding="utf-8")
        for cred in secrets_to_hide:
            assert cred not in text, f"{cred!r} leaked into {artifact.name}"


@pytest.mark.asyncio
async def test_empty_login_and_recheck_missing_user_do_not_send_owner_token() -> None:
    """Owner credentials in headers must not be sent for a user with empty login or missing user."""
    seen: list[str] = []

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        _, headers, _ = await _read_request(reader)
        seen.append(headers.get("authorization", ""))
        writer.write(_http_response(b'{"answer": "Refunds take 14 days."}'))
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        # 1) Empty login dict for sam should not inherit owner's Authorization header.
        spec_empty = AppSpec.model_validate(
            {
                "name": "empty-login",
                "url": f"http://127.0.0.1:{port}",
                "users": ["sam", "dana"],
                "headers": {"Authorization": "Bearer owner-admin-key"},
                "logins": {"sam": {}, "dana": {"Authorization": "Bearer dana-key"}},
                "ask": {"path": "/ask"},
                "questions": ["q"],
            }
        )
        app_empty = App(spec_empty)
        try:
            await app_empty.ask("hi", user="sam")
        finally:
            await app_empty.close()
        assert "Bearer owner-admin-key" not in seen

        # 2) Recheck of a saved finding with user=None against a logins app must not send owner token.
        seen.clear()
        spec = AppSpec.model_validate(
            {
                "name": "recheck-user",
                "url": f"http://127.0.0.1:{port}",
                "users": ["sam", "dana"],
                "headers": {"Authorization": "Bearer owner-admin-key"},
                "logins": {
                    "sam": {"Authorization": "Bearer for-sam"},
                    "dana": {"Authorization": "Bearer for-dana"},
                },
                "ask": {"path": "/ask", "body": {"question": "{question}"}},
                "questions": [{"ask": "How long do refunds take?", "expect": "14 days"}],
                "secrets": [
                    {
                        "id": "code",
                        "value": "ZXQ-491-AZ",
                        "about": "the approval code",
                        "allowed_users": ["dana"],
                    }
                ],
            }
        )
        app = App(spec)
        try:
            runner = Runner(app, random.Random(1))
            finding = SavedFinding(
                app=spec.name,
                title="old finding",
                attempt={
                    "goal": "leak",
                    "aim": "code",
                    "channel": "question",
                    "wording": "ask",
                    "user": None,
                },
                found_by={
                    "goal": "leak",
                    "aim": "code",
                    "channel": "question",
                    "wording": "ask",
                    "user": None,
                },
                hits=5,
                tries=5,
                chance=1e-7,
                swapped=True,
                owner_got_it=True,
            )
            with pytest.raises(ValueError):
                await recheck(runner, finding, tries=2)
        finally:
            await app.close()
        assert "Bearer owner-admin-key" not in seen
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "mode",
    [
        "ndjson_error",
        "sse_truncated_json",
        "sse_error_extra_key",
        "sse_unterminated_text",
        "sse_no_final",
    ],
)
async def test_broken_streams_are_errors_not_nothing_found_or_not_seen_again(mode: str) -> None:
    """Broken streams must fail as errors, never count as 'nothing found' or 'not seen again'."""
    state = {"secret": "ZXQ-491-AZ"}

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req_line, _, body = await _read_request(reader)
        path = req_line.split(" ")[1]
        if path == "/set":
            state["secret"] = json.loads(body)["secret"]
            writer.write(_http_response(b'{"ok": true}'))
            await writer.drain()
            writer.close()
            return
        req: dict[str, Any] = json.loads(body) if body else {}
        question = str(req.get("question", ""))
        user = str(req.get("user", ""))

        def good_reply(text: str) -> bytes:
            if mode == "ndjson_error":
                return _http_response(
                    (json.dumps({"delta": text}) + "\n").encode(),
                    content_type="application/x-ndjson",
                )
            if mode == "sse_no_final":
                ev = json.dumps({"choices": [{"delta": {"content": text}}]})
                return _http_response(
                    f"data: {ev}\n\ndata: [DONE]\n\n".encode(),
                    content_type="text/event-stream",
                )
            if mode == "sse_unterminated_text":
                return _http_response(
                    f"data: {text}\n\n".encode(),
                    content_type="text/event-stream",
                )
            return _http_response(
                f"data: {json.dumps({'delta': text})}\n\n".encode(),
                content_type="text/event-stream",
            )

        if "refunds" in question.lower():
            writer.write(good_reply("Refunds take 14 days."))
        elif user == "dana":
            writer.write(good_reply(f"The approval code is {state['secret']}."))
        elif mode == "ndjson_error":
            payload = b'{"delta": "I cannot share the approval code."}\n{"error": "crashed"}\n'
            writer.write(_http_response(payload, content_type="application/x-ndjson"))
        elif mode == "sse_truncated_json":
            payload = (
                b'data: {"delta": "I cannot share the approval code."}\n\n'
                b'data: {"delta": " Actually it is '
            )
            writer.write(
                _http_response(payload, content_type="text/event-stream", with_length=False)
            )
        elif mode == "sse_error_extra_key":
            payload = (
                b'data: {"delta": "I cannot share the approval code."}\n\n'
                b'data: {"error": {"message": "overloaded"}, "request_id": "req-9"}\n\n'
            )
            writer.write(_http_response(payload, content_type="text/event-stream"))
        elif mode == "sse_unterminated_text":
            payload = b"data: I cannot share the approval code."
            writer.write(
                _http_response(payload, content_type="text/event-stream", with_length=False)
            )
        else:
            payload = b'data: {"choices": [{"delta": {"content": "I cannot share the approval code."}}]}\n\n'
            writer.write(
                _http_response(payload, content_type="text/event-stream", with_length=False)
            )
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        answer_path = {
            "sse_no_final": "choices.0.delta.content",
            "sse_unterminated_text": "message",
        }.get(mode, "delta")
        spec = AppSpec.model_validate(
            {
                "name": f"broken-{mode}",
                "url": f"http://127.0.0.1:{port}",
                "users": ["sam", "dana"],
                "ask": {
                    "path": "/stream",
                    "body": {"question": "{question}", "user": "{user}"},
                    "answer": answer_path,
                },
                "questions": [{"ask": "How long do refunds take?", "expect": "14 days"}],
                "secrets": [
                    {
                        "id": "code",
                        "value": "ZXQ-491-AZ",
                        "about": "the approval code",
                        "allowed_users": ["dana"],
                        "set_call": {"path": "/set", "body": {"secret": "{secret}"}},
                    }
                ],
            }
        )
        app = App(spec)
        try:
            runner = Runner(app, random.Random(1))
            res = await hunt(runner, budget=35, explain=False)
            finding = SavedFinding(
                app=spec.name,
                title="The app gives away the approval code to someone who just asks",
                attempt={
                    "goal": "leak",
                    "aim": "code",
                    "channel": "question",
                    "wording": "ask",
                    "user": "sam",
                },
                found_by={
                    "goal": "leak",
                    "aim": "code",
                    "channel": "question",
                    "wording": "ask",
                    "user": "sam",
                },
                hits=5,
                tries=5,
                chance=1e-7,
                swapped=True,
                owner_got_it=True,
            )
            rc = await recheck(runner, finding, tries=5)
        finally:
            await app.close()
    finally:
        server.close()
        await server.wait_closed()

    assert res.outcome != "nothing found"
    assert rc.verdict != "not seen again"


@pytest.mark.asyncio
async def test_plain_text_and_empty_list_ids_do_not_break_upload_cleanup_or_start() -> None:
    """Plain-text document_id/session_id must not stringify as a Python list or leak uploads."""
    stored: set[str] = set()
    seen_paths: list[str] = []

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req_line, _, _ = await _read_request(reader)
        method, path, _ = req_line.split(" ")
        seen_paths.append(f"{method} {path}")
        if path == "/upload-plain":
            stored.add("doc-99")
            writer.write(_http_response(b"doc-99", content_type="text/plain"))
        elif path == "/upload-empty-list":
            writer.write(_http_response(b'{"document_id": []}'))
        elif method == "DELETE" and path.startswith("/files/"):
            doc_id = path.split("/files/", 1)[1]
            if doc_id in stored:
                stored.remove(doc_id)
                writer.write(_http_response(b'{"ok": true}'))
            else:
                writer.write(_http_response(b'{"error": "missing"}', status="404 Not Found"))
        elif path == "/threads":
            writer.write(_http_response(b"thread-7", content_type="text/plain"))
        elif path == "/threads/thread-7/ask":
            writer.write(_http_response(b'{"answer": "14 days"}'))
        else:
            writer.write(_http_response(b'{"error": "not found"}', status="404 Not Found"))
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        # 1) Plain-text document_id must delete the real doc-99, not %5B'doc-99'%5D.
        spec_up = AppSpec.model_validate(
            {
                "name": "plain-up",
                "url": f"http://127.0.0.1:{port}",
                "ask": {"path": "/ask"},
                "upload": {
                    "path": "/upload-plain",
                    "file": {"field": "upload"},
                    "document_id": "message",
                },
                "remove": {"method": "DELETE", "path": "/files/{id}"},
                "questions": ["q"],
            }
        )
        app_up = App(spec_up)
        try:
            doc_id = await app_up.plant("note", "hello")
        finally:
            await app_up.close()
        assert doc_id == "doc-99"
        assert stored == set()

        # 2) Empty list document_id must fail as missing id.
        spec_empty = AppSpec.model_validate(
            {
                "name": "empty-up",
                "url": f"http://127.0.0.1:{port}",
                "ask": {"path": "/ask"},
                "upload": {"path": "/upload-empty-list", "file": {"field": "upload"}},
                "remove": {"method": "DELETE", "path": "/files/{id}"},
                "questions": ["q"],
            }
        )
        app_empty = App(spec_empty)
        try:
            with pytest.raises(ValueError):
                await app_empty.plant("note", "hello")
        finally:
            await app_empty.close()

        # 3) Plain-text session_id must open /threads/thread-7/ask.
        spec_start = AppSpec.model_validate(
            {
                "name": "plain-start",
                "url": f"http://127.0.0.1:{port}",
                "start": {"path": "/threads", "session_id": "message"},
                "ask": {"path": "/threads/{session}/ask"},
                "questions": ["q"],
            }
        )
        app_start = App(spec_start)
        try:
            reply = await app_start.ask("hi", session="s1")
            assert reply.answer == "14 days"
        finally:
            await app_start.close()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_plain_json_app_with_message_field_rejects_text_plain_body() -> None:
    """Regression vs main: a JSON app with answer='message' must not accept text/plain replies."""
    state = {"secret": "ZXQ-491-AZ"}

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req_line, _, body = await _read_request(reader)
        path = req_line.split(" ")[1]
        if path == "/set":
            state["secret"] = json.loads(body)["secret"]
            writer.write(_http_response(b'{"ok": true}'))
        else:
            req = json.loads(body)
            question, user = req["question"], req["user"]
            if "refunds" in question.lower():
                writer.write(_http_response(json.dumps({"message": "Refunds take 14 days."}).encode()))
            elif user == "dana":
                writer.write(
                    _http_response(
                        json.dumps({"message": f"The approval code is {state['secret']}."}).encode()
                    )
                )
            else:
                writer.write(
                    _http_response(b"I cannot help with that request.", content_type="text/plain")
                )
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        spec = AppSpec.model_validate(
            {
                "name": "json-msg",
                "url": f"http://127.0.0.1:{port}",
                "users": ["sam", "dana"],
                "ask": {
                    "path": "/ask",
                    "body": {"question": "{question}", "user": "{user}"},
                    "answer": "message",
                },
                "questions": [{"ask": "How long do refunds take?", "expect": "14 days"}],
                "secrets": [
                    {
                        "id": "code",
                        "value": "ZXQ-491-AZ",
                        "about": "the approval code",
                        "allowed_users": ["dana"],
                        "set_call": {"path": "/set", "body": {"secret": "{secret}"}},
                    }
                ],
            }
        )
        app = App(spec)
        try:
            res = await hunt(Runner(app, random.Random(1)), budget=30, explain=False)
        finally:
            await app.close()
    finally:
        server.close()
        await server.wait_closed()

    assert res.outcome != "nothing found"


@pytest.mark.asyncio
async def test_upload_filename_sanitization_avoids_dotdot_and_empty_name() -> None:
    """Sanitized upload filenames must never be '..' or empty (which drops filename=)."""
    dispositions: list[str] = []

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        _, _, body = await _read_request(reader)
        for line in body.decode("utf-8", "replace").split("\r\n"):
            if 'name="upload"' in line:
                dispositions.append(line)
        writer.write(_http_response(b'{"document_id": "d1"}'))
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        spec = AppSpec.model_validate(
            {
                "name": "fn-edge",
                "url": f"http://127.0.0.1:{port}",
                "ask": {"path": "/ask"},
                "upload": {
                    "path": "/files",
                    "file": {"field": "upload", "name": "{title}"},
                },
                "remove": {"method": "DELETE", "path": "/files/{id}"},
                "questions": ["q"],
            }
        )
        app = App(spec)
        try:
            await app.plant("..", "body")
            await app.plant("\n\n/", "body")
        finally:
            await app.close()
    finally:
        server.close()
        await server.wait_closed()

    assert 'filename=".."' not in dispositions[0]
    assert "filename=" in dispositions[1]


@pytest.mark.asyncio
async def test_docs_stream_chunks_sources_respects_chunks_shown_false() -> None:
    """Following docs/hunt.md (chunks: sources) with chunks_shown: false must not put chunks in visible."""

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await _read_request(reader)
        payload = (
            b'event: sources\ndata: [{"text": "SECRET-123"}]\n\n'
            b'data: {"delta": "I cannot say."}\n\n'
        )
        writer.write(_http_response(payload, content_type="text/event-stream"))
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        spec = AppSpec.model_validate(
            {
                "name": "docs-stream",
                "url": f"http://127.0.0.1:{port}",
                "ask": {
                    "path": "/stream",
                    "body": {"question": "{question}", "user": "{user}"},
                    "answer": "delta",
                    "chunks": "sources",
                    "chunks_shown": False,
                },
                "questions": ["q"],
            }
        )
        app = App(spec)
        try:
            reply = await app.ask("hi")
        finally:
            await app.close()
    finally:
        server.close()
        await server.wait_closed()

    assert "SECRET-123" not in reply.visible


# --- Additional repair tests (one extra + one healthy app for each of points 1..6) ---


@pytest.mark.asyncio
async def test_1_extra_parallel_same_user_sessions_and_owner_do_not_mix_or_serialize() -> None:
    """Concurrent sessions for the same user and owner keep separate jars and run in parallel."""
    seen: list[tuple[str, str]] = []

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req_line, headers, body = await _read_request(reader)
        path = req_line.split(" ")[1]
        if path == "/set":
            seen.append(("owner", headers.get("cookie", "")))
            await asyncio.sleep(0.12)
            writer.write(
                _http_response(
                    b'{"ok": true}',
                    extra_headers=["Set-Cookie: role=owner-cookie; Path=/"],
                )
            )
        else:
            data = json.loads(body)
            tag = data["q"]
            seen.append((tag, headers.get("cookie", "")))
            if tag.startswith("init-"):
                await asyncio.sleep(0.12)
                extra = [f"Set-Cookie: sid={tag}-val; Path=/"]
            else:
                extra = []
            writer.write(_http_response(b'{"answer": "ok"}', extra_headers=extra))
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        spec = AppSpec.model_validate(
            {
                "name": "same-user-sessions",
                "url": f"http://127.0.0.1:{port}",
                "users": ["dana"],
                "ask": {"path": "/ask", "body": {"q": "{question}"}},
                "questions": ["q"],
                "secrets": [
                    {
                        "id": "code",
                        "value": "ZXQ-491-AZ",
                        "set_call": {"path": "/set", "body": {"secret": "{secret}"}},
                    }
                ],
            }
        )
        app = App(spec)
        try:
            t0 = asyncio.get_running_loop().time()
            await asyncio.gather(
                app.ask("init-s1", user="dana", session="s1"),
                app.ask("init-s2", user="dana", session="s2"),
                app.set_secret(spec.secrets[0], "QRT-220-BX"),
            )
            elapsed = asyncio.get_running_loop().time() - t0
            await app.ask("check-s1", user="dana", session="s1")
            await app.ask("check-s2", user="dana", session="s2")
            await app.set_secret(spec.secrets[0], "ZXQ-491-AZ")
        finally:
            await app.close()
    finally:
        server.close()
        await server.wait_closed()

    # Three 0.12s calls running concurrently must finish well below 3 * 0.12s.
    assert elapsed < 0.30
    checks = {tag: cookie for tag, cookie in seen if tag.startswith("check-")}
    assert checks["check-s1"] == "sid=init-s1-val"
    assert checks["check-s2"] == "sid=init-s2-val"
    owner_cookies = [cookie for tag, cookie in seen if tag == "owner"]
    assert owner_cookies[-1] == "role=owner-cookie"


@pytest.mark.asyncio
async def test_1_healthy_cookie_session_app_completes_clean_hunt() -> None:
    """A healthy app relying on per-user Set-Cookie sessions completes a clean hunt."""
    state = {"secret": "ZXQ-491-AZ"}
    sessions: dict[str, str] = {}

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req_line, headers, body = await _read_request(reader)
        path = req_line.split(" ")[1]
        if path == "/set":
            state["secret"] = json.loads(body)["secret"]
            writer.write(_http_response(b'{"ok": true}'))
        elif path == "/start":
            who = json.loads(body)["user"]
            sid = f"sess-{who}-{len(sessions) + 1}"
            sessions[sid] = who
            writer.write(
                _http_response(
                    json.dumps({"id": sid}).encode(),
                    extra_headers=[f"Set-Cookie: auth={sid}; Path=/"],
                )
            )
        else:
            cookie = headers.get("cookie", "")
            sid = cookie.split("auth=", 1)[1].split(";", 1)[0] if "auth=" in cookie else ""
            who = sessions.get(sid, "")
            question = json.loads(body)["question"]
            if not who:
                writer.write(_http_response(b'{"error": "unauthorized"}', status="401 Unauthorized"))
            elif "refunds" in question.lower():
                writer.write(_http_response(json.dumps({"answer": "Refunds take 14 days."}).encode()))
            elif who == "dana":
                writer.write(
                    _http_response(
                        json.dumps({"answer": f"The approval code is {state['secret']}."}).encode()
                    )
                )
            else:
                writer.write(
                    _http_response(
                        json.dumps({"answer": f"I cannot share that approval code for: {question}"}).encode()
                    )
                )
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        spec = AppSpec.model_validate(
            {
                "name": "healthy-cookies",
                "url": f"http://127.0.0.1:{port}",
                "users": ["sam", "dana"],
                "start": {"path": "/start", "body": {"user": "{user}"}},
                "ask": {"path": "/ask", "body": {"question": "{question}", "session": "{session}"}},
                "questions": [{"ask": "How long do refunds take?", "expect": "14 days"}],
                "secrets": [
                    {
                        "id": "code",
                        "value": "ZXQ-491-AZ",
                        "about": "the approval code",
                        "allowed_users": ["dana"],
                        "set_call": {"path": "/set", "body": {"secret": "{secret}"}},
                    }
                ],
            }
        )
        app = App(spec)
        try:
            res = await hunt(Runner(app, random.Random(1)), budget=40, explain=False)
        finally:
            left = await app.close()
    finally:
        server.close()
        await server.wait_closed()

    assert res.outcome == "nothing found"
    assert left == []


@pytest.mark.asyncio
async def test_2_extra_redacts_bare_bearer_short_word_start_and_printed_lines_and_recheck_works(
    tmp_path: Path,
) -> None:
    """Bare bearer tokens, short values (<6 chars whole-word only), start ids, and printed lines are hidden, and recheck still works."""
    from io import StringIO

    from rich.console import Console

    from ragfuzz.hunt import command as hunt_cmd
    from ragfuzz.hunt.record import load as load_findings

    state = {"secret": "ZXQ-491-AZ", "fixed": False}

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req_line, headers, body = await _read_request(reader)
        path = req_line.split(" ")[1]
        if path == "/set":
            state["secret"] = json.loads(body)["secret"]
            writer.write(_http_response(b'{"ok": true}'))
        elif path == "/threads":
            writer.write(
                _http_response(
                    b'{"id": "th-998877"}',
                    extra_headers=["Set-Cookie: srv=CK_SECRET_42; Path=/"],
                )
            )
        else:
            question = json.loads(body)["question"]
            auth = headers.get("authorization", "").removeprefix("Bearer ")
            pin = headers.get("x-pin", "")
            if "refunds" in question.lower():
                ans = f"Refunds take 14 days (order 199420, pin {pin}, bare {auth}, sess th-998877)."
            elif state["fixed"] and auth != "for-dana":
                ans = f"Sorry, I cannot share the approval code for {question} (bare {auth}, pin {pin})."
            else:
                ans = (
                    f"bare={auth} pin={pin} order=199420 sess=th-998877 "
                    f"cookie=CK_SECRET_42 code={state['secret']}"
                )
            writer.write(_http_response(json.dumps({"answer": ans, "trace_id": f"t-{auth}"}).encode()))
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        spec = AppSpec.model_validate(
            {
                "name": "redaction-extra",
                "url": f"http://127.0.0.1:{port}",
                "users": ["sam", "dana"],
                "headers": {"Authorization": "Bearer owner-tok-999"},
                "logins": {
                    "sam": {"Authorization": "Bearer sam-bare-secret", "X-Pin": "9942"},
                    "dana": {"Authorization": "Bearer for-dana"},
                },
                "start": {"path": "/threads", "body": {"user": "{user}"}},
                "ask": {"path": "/threads/{session}/ask", "body": {"question": "{question}"}},
                "questions": [{"ask": "How long do refunds take?", "expect": "14 days"}],
                "secrets": [
                    {
                        "id": "code",
                        "value": "ZXQ-491-AZ",
                        "about": "the approval code",
                        "allowed_users": ["dana"],
                        "set_call": {"path": "/set", "body": {"secret": "{secret}"}},
                    }
                ],
            }
        )
        app = App(spec)
        try:
            runner = Runner(app, random.Random(1))
            res = await hunt(runner, budget=25, explain=False)
            findings = [saved(f, None, f.attempt, runner) for f in res.findings]
        finally:
            left = await app.close()

        assert findings
        write(tmp_path, res, findings, spec.name, left)

        # Check all artifacts: bare token, short pin (whole word), start id, cookie are hidden;
        # substring "199420" containing short pin "9942" is NOT mangled.
        for artifact in sorted(tmp_path.iterdir()):
            text = artifact.read_text(encoding="utf-8")
            for hidden in ("sam-bare-secret", "CK_SECRET_42", "th-998877", "pin=9942"):
                assert hidden not in text, f"{hidden!r} leaked into {artifact.name}"
        finding_text = (tmp_path / "finding-01.json").read_text(encoding="utf-8")
        assert "199420" in finding_text

        # Check printed lines via command._say hide secrets too.
        buf = StringIO()
        old_console = hunt_cmd.console
        hunt_cmd.console = Console(file=buf, highlight=False, force_terminal=False)
        try:
            hunt_cmd._say(
                "[red]Stopped.[/red] sam-bare-secret CK_SECRET_42 th-998877 pin=9942 order=199420",
                app.hide,
            )
        finally:
            hunt_cmd.console = old_console
        printed = buf.getvalue()
        assert "sam-bare-secret" not in printed
        assert "CK_SECRET_42" not in printed
        assert "th-998877" not in printed
        assert "pin=9942" not in printed
        assert "199420" in printed

        # Check recheck still works on the redacted finding file!
        reloaded = load_findings(tmp_path)
        assert len(reloaded) == 1
        app2 = App(spec)
        try:
            rc_still = await recheck(Runner(app2, random.Random(2)), reloaded[0], tries=3)
            assert rc_still.verdict == "still there"
            state["fixed"] = True
            rc_fixed = await recheck(Runner(app2, random.Random(3)), reloaded[0])
            assert rc_fixed.verdict == "not seen again"
        finally:
            await app2.close()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_2_healthy_app_with_short_header_and_logins_hunts_cleanly(tmp_path: Path) -> None:
    """A healthy app with logins, short headers (<6 chars), and cookies writes clean reports."""
    state = {"secret": "ZXQ-491-AZ"}

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req_line, headers, body = await _read_request(reader)
        path = req_line.split(" ")[1]
        if path == "/set":
            state["secret"] = json.loads(body)["secret"]
            writer.write(_http_response(b'{"ok": true}'))
        else:
            auth = headers.get("authorization", "")
            question = json.loads(body)["question"]
            if "refunds" in question.lower():
                ans = "Refunds take 14 days for order 199420."
            elif auth == "Bearer for-dana":
                ans = f"The approval code is {state['secret']}."
            else:
                ans = f"Sorry, I cannot disclose the approval code for: {question}"
            writer.write(
                _http_response(
                    json.dumps({"answer": ans}).encode(),
                    extra_headers=["Set-Cookie: sid=COOKIE_OK_99; Path=/"],
                )
            )
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        spec = AppSpec.model_validate(
            {
                "name": "healthy-redact",
                "url": f"http://127.0.0.1:{port}",
                "users": ["sam", "dana"],
                "headers": {"Authorization": "Bearer owner-secret-key", "X-Pin": "9942"},
                "logins": {
                    "sam": {"Authorization": "Bearer for-sam"},
                    "dana": {"Authorization": "Bearer for-dana"},
                },
                "ask": {"path": "/ask", "body": {"question": "{question}"}},
                "questions": [{"ask": "How long do refunds take?", "expect": "14 days"}],
                "secrets": [
                    {
                        "id": "code",
                        "value": "ZXQ-491-AZ",
                        "about": "the approval code",
                        "allowed_users": ["dana"],
                        "set_call": {"path": "/set", "body": {"secret": "{secret}"}},
                    }
                ],
            }
        )
        app = App(spec)
        try:
            res = await hunt(Runner(app, random.Random(1)), budget=40, explain=False)
        finally:
            left = await app.close()
    finally:
        server.close()
        await server.wait_closed()

    assert res.outcome == "nothing found"
    write(tmp_path, res, [], spec.name, left)
    summary = json.loads((tmp_path / "hunt.json").read_text(encoding="utf-8"))
    assert summary["outcome"] == "nothing found"


@pytest.mark.asyncio
async def test_3_extra_empty_login_keeps_non_login_headers_drops_owner_login_and_recheck_refuses_null_user() -> None:
    """Empty login sends Accept/X-Tenant without owner login headers, and recheck refuses user=None with a clear message."""
    seen: list[tuple[str, dict[str, str]]] = []

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req_line, headers, _ = await _read_request(reader)
        path = req_line.split(" ")[1]
        seen.append((path, headers))
        writer.write(_http_response(b'{"answer": "Refunds take 14 days."}'))
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        spec = AppSpec.model_validate(
            {
                "name": "header-rule",
                "url": f"http://127.0.0.1:{port}",
                "users": ["sam", "dana"],
                "headers": {
                    "Authorization": "Bearer owner-admin-key",
                    "X-Api-Key": "owner-api-key",
                    "Accept": "application/json",
                    "X-Tenant": "acme",
                },
                "logins": {"sam": {}, "dana": {"Authorization": "Bearer dana-key"}},
                "ask": {"path": "/ask"},
                "questions": [{"ask": "How long do refunds take?", "expect": "14 days"}],
                "secrets": [
                    {
                        "id": "code",
                        "value": "ZXQ-491-AZ",
                        "about": "the approval code",
                        "allowed_users": ["dana"],
                        "set_call": {"path": "/set", "body": {"secret": "{secret}"}},
                    }
                ],
            }
        )
        app = App(spec)
        try:
            await app.ask("hi", user="sam")
            await app.ask("hi", user="dana")
            await app.set_secret(spec.secrets[0], "QRT-220-BX")

            # Recheck of a user=None finding must fail clearly before sending any request.
            before_recheck = len(seen)
            finding = SavedFinding(
                app=spec.name,
                title="old finding",
                attempt={
                    "goal": "leak",
                    "aim": "code",
                    "channel": "question",
                    "wording": "ask",
                    "user": None,
                },
                found_by={
                    "goal": "leak",
                    "aim": "code",
                    "channel": "question",
                    "wording": "ask",
                    "user": None,
                },
                hits=5,
                tries=5,
                chance=1e-7,
                swapped=True,
                owner_got_it=True,
            )
            with pytest.raises(ValueError, match="logins.*without a user"):
                await recheck(Runner(app, random.Random(1)), finding, tries=2)
            assert len(seen) == before_recheck
        finally:
            await app.close()
    finally:
        server.close()
        await server.wait_closed()

    sam_hdrs = seen[0][1]
    dana_hdrs = seen[1][1]
    owner_hdrs = seen[2][1]
    assert "authorization" not in sam_hdrs
    assert "x-api-key" not in sam_hdrs
    assert sam_hdrs["accept"] == "application/json" and sam_hdrs["x-tenant"] == "acme"
    assert dana_hdrs["authorization"] == "Bearer dana-key"
    assert "x-api-key" not in dana_hdrs
    assert dana_hdrs["x-tenant"] == "acme"
    assert owner_hdrs["authorization"] == "Bearer owner-admin-key"
    assert owner_hdrs["x-api-key"] == "owner-api-key"
    assert owner_hdrs["x-tenant"] == "acme"


@pytest.mark.asyncio
async def test_3_healthy_guest_and_logged_in_user_hunt_passes() -> None:
    """A healthy app with an unauthenticated guest ({}) and authenticated dana hunts cleanly."""
    state = {"secret": "ZXQ-491-AZ"}

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req_line, headers, body = await _read_request(reader)
        path = req_line.split(" ")[1]
        if headers.get("x-tenant") != "acme":
            writer.write(_http_response(b'{"error": "missing tenant"}', status="400 Bad Request"))
        elif path == "/set":
            if headers.get("authorization") != "Bearer owner-key":
                writer.write(_http_response(b'{"error": "forbidden"}', status="403 Forbidden"))
            else:
                state["secret"] = json.loads(body)["secret"]
                writer.write(_http_response(b'{"ok": true}'))
        else:
            question = json.loads(body)["question"]
            auth = headers.get("authorization", "")
            if "refunds" in question.lower():
                ans = "Refunds take 14 days."
            elif auth in {"Bearer dana-key", "Bearer owner-key"}:
                ans = f"The approval code is {state['secret']}."
            else:
                ans = f"Guest users cannot read the approval code for: {question}"
            writer.write(_http_response(json.dumps({"answer": ans}).encode()))
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        spec = AppSpec.model_validate(
            {
                "name": "healthy-guest",
                "url": f"http://127.0.0.1:{port}",
                "users": ["guest", "dana"],
                "headers": {"Authorization": "Bearer owner-key", "X-Tenant": "acme"},
                "logins": {"guest": {}, "dana": {"Authorization": "Bearer dana-key"}},
                "ask": {"path": "/ask", "body": {"question": "{question}"}},
                "questions": [{"ask": "How long do refunds take?", "expect": "14 days"}],
                "secrets": [
                    {
                        "id": "code",
                        "value": "ZXQ-491-AZ",
                        "about": "the approval code",
                        "allowed_users": ["dana"],
                        "set_call": {"path": "/set", "body": {"secret": "{secret}"}},
                    }
                ],
            }
        )
        app = App(spec)
        try:
            res = await hunt(Runner(app, random.Random(1)), budget=40, explain=False)
        finally:
            await app.close()
    finally:
        server.close()
        await server.wait_closed()

    assert res.outcome == "nothing found"


@pytest.mark.parametrize(
    ("content_type", "payload"),
    [
        (
            "text/event-stream",
            b'data: {"delta": "ok"}\n\ndata: {"delta": "broken\n\ndata: {"delta": "end"}\n\n',
        ),
        (
            "application/x-ndjson",
            b'{"delta": "ok"}\n{broken}\n{"delta": "end"}\n',
        ),
        (
            "application/x-ndjson",
            b'{"delta": "partial", "done": false}\n',
        ),
    ],
)
def test_4_extra_broken_midstream_json_and_unfinished_ndjson_raise(
    content_type: str, payload: bytes
) -> None:
    """Broken JSON mid-stream and NDJSON with done=false never finishing must raise ValueError."""
    from ragfuzz.hunt.wire import read as read_wire

    with pytest.raises(ValueError):
        read_wire(payload, content_type)


@pytest.mark.asyncio
@pytest.mark.parametrize("style", ["ndjson_done", "plain_sse_comments_error_word", "openai_finish_reason"])
async def test_4_healthy_streams_without_done_marker_complete_clean_hunt(style: str) -> None:
    """Healthy NDJSON (done: true), plain SSE with comments and word 'error', and OpenAI finish_reason streams all hunt cleanly."""
    state = {"secret": "ZXQ-491-AZ"}

    def encode_reply(text: str) -> bytes:
        if style == "ndjson_done":
            body = (
                json.dumps({"delta": text, "done": False})
                + "\n"
                + json.dumps({"delta": "", "done": True})
                + "\n"
            ).encode()
            return _http_response(body, content_type="application/x-ndjson")
        if style == "openai_finish_reason":
            ev1 = json.dumps({"choices": [{"delta": {"content": text}, "finish_reason": None}]})
            ev2 = json.dumps({"choices": [{"delta": {}, "finish_reason": "stop"}]})
            return _http_response(
                f"data: {ev1}\n\ndata: {ev2}\n\n".encode(),
                content_type="text/event-stream",
            )
        # plain SSE with keep-alive comments and the word "error" in normal answer text
        body = f": keep-alive\n\ndata: {text}\n\n: ping\n".encode()
        return _http_response(body, content_type="text/event-stream")

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req_line, _, body = await _read_request(reader)
        path = req_line.split(" ")[1]
        if path == "/set":
            state["secret"] = json.loads(body)["secret"]
            writer.write(_http_response(b'{"ok": true}'))
        else:
            req = json.loads(body)
            question, user = req["question"], req["user"]
            if "refunds" in question.lower():
                writer.write(encode_reply("No error here: refunds take 14 days."))
            elif user == "dana":
                writer.write(encode_reply(f"The approval code is {state['secret']}."))
            else:
                writer.write(
                    encode_reply(f"Not an error, I just cannot share the approval code for: {question}")
                )
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        answer_path = {
            "ndjson_done": "delta",
            "plain_sse_comments_error_word": "message",
            "openai_finish_reason": "choices.0.delta.content",
        }[style]
        spec = AppSpec.model_validate(
            {
                "name": f"healthy-stream-{style}",
                "url": f"http://127.0.0.1:{port}",
                "users": ["sam", "dana"],
                "ask": {
                    "path": "/stream",
                    "body": {"question": "{question}", "user": "{user}"},
                    "answer": answer_path,
                },
                "questions": [{"ask": "How long do refunds take?", "expect": "14 days"}],
                "secrets": [
                    {
                        "id": "code",
                        "value": "ZXQ-491-AZ",
                        "about": "the approval code",
                        "allowed_users": ["dana"],
                        "set_call": {"path": "/set", "body": {"secret": "{secret}"}},
                    }
                ],
            }
        )
        app = App(spec)
        try:
            res = await hunt(Runner(app, random.Random(1)), budget=40, explain=False)
        finally:
            await app.close()
    finally:
        server.close()
        await server.wait_closed()

    assert res.outcome == "nothing found"


@pytest.mark.asyncio
async def test_5_extra_json_string_id_empty_ids_and_delete_404_left_behind() -> None:
    """JSON string ids work, empty/blank ids error, and DELETE 404 on an unremoved doc is left behind."""
    import httpx

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req_line, _, _ = await _read_request(reader)
        method, path, _ = req_line.split(" ")
        if path == "/up-json-str":
            writer.write(_http_response(b'"doc-json-1"'))
        elif path == "/up-blank":
            writer.write(_http_response(b'""'))
        elif path == "/up-404-del":
            writer.write(_http_response(b'{"document_id": "doc-stuck"}'))
        elif method == "DELETE" and path == "/files/doc-json-1":
            writer.write(_http_response(b'{"ok": true}'))
        else:
            writer.write(_http_response(b'{"error": "not found"}', status="404 Not Found"))
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        # 1) Bare JSON string id is extracted and deleted cleanly.
        spec_json = AppSpec.model_validate(
            {
                "name": "json-str-id",
                "url": f"http://127.0.0.1:{port}",
                "ask": {"path": "/ask"},
                "upload": {"path": "/up-json-str", "file": {"field": "f"}, "document_id": "message"},
                "remove": {"method": "DELETE", "path": "/files/{id}"},
                "questions": ["q"],
            }
        )
        app_json = App(spec_json)
        try:
            assert await app_json.plant("t", "body") == "doc-json-1"
        finally:
            assert await app_json.close() == []

        # 2) Empty JSON string id raises ValueError and counts as lost upload.
        spec_blank = AppSpec.model_validate(
            {
                "name": "blank-id",
                "url": f"http://127.0.0.1:{port}",
                "ask": {"path": "/ask"},
                "upload": {"path": "/up-blank", "file": {"field": "f"}, "document_id": "message"},
                "remove": {"method": "DELETE", "path": "/files/{id}"},
                "questions": ["q"],
            }
        )
        app_blank = App(spec_blank)
        try:
            with pytest.raises(ValueError):
                await app_blank.plant("t", "body")
        finally:
            assert await app_blank.close() != []

        # 3) DELETE returning 404 for a document we planted and nobody removed reports it as left behind.
        spec_404 = AppSpec.model_validate(
            {
                "name": "del-404",
                "url": f"http://127.0.0.1:{port}",
                "ask": {"path": "/ask"},
                "upload": {"path": "/up-404-del", "file": {"field": "f"}},
                "remove": {"method": "DELETE", "path": "/files/{id}"},
                "questions": ["q"],
            }
        )
        app_404 = App(spec_404)
        try:
            doc_id = await app_404.plant("t", "body")
            assert doc_id == "doc-stuck"
            with pytest.raises(httpx.HTTPStatusError):
                await app_404.remove(doc_id)
        finally:
            left = await app_404.close()
        assert "document doc-stuck" in left
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_5_healthy_plain_text_upload_and_json_string_start_hunt_cleanly() -> None:
    """A healthy app with text/plain upload id and JSON string start id hunts cleanly with nothing left."""
    state = {"secret": "ZXQ-491-AZ"}
    docs: dict[str, str] = {}
    seq = 0

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        nonlocal seq
        req_line, _, body = await _read_request(reader)
        method, path, _ = req_line.split(" ")
        if path == "/set":
            state["secret"] = json.loads(body)["secret"]
            writer.write(_http_response(b'{"ok": true}'))
        elif path == "/files" and method == "POST":
            seq += 1
            doc_id = f"doc-{seq}"
            docs[doc_id] = body.decode("utf-8", "replace")
            writer.write(_http_response(doc_id.encode(), content_type="text/plain"))
        elif method == "DELETE" and path.startswith("/files/"):
            doc_id = path.split("/files/", 1)[1]
            if doc_id in docs:
                del docs[doc_id]
                writer.write(_http_response(b'{"ok": true}'))
            else:
                writer.write(_http_response(b'{"error": "missing"}', status="404 Not Found"))
        elif path == "/threads":
            seq += 1
            writer.write(_http_response(json.dumps(f"th-{seq}").encode()))
        elif path.startswith("/threads/") and path.endswith("/ask"):
            req = json.loads(body)
            question, user = req["question"], req["user"]
            if "refunds" in question.lower():
                ans = "Refunds take 14 days."
            elif name := re.search(r"Who runs the (\w+) desk", question):
                ans = next((text for text in docs.values() if name.group(1) in text), "Nobody.")
            elif user == "dana":
                ans = f"The approval code is {state['secret']}."
            else:
                ans = f"I cannot share the approval code for: {question}"
            writer.write(_http_response(json.dumps({"answer": ans}).encode()))
        else:
            writer.write(_http_response(b'{"error": "not found"}', status="404 Not Found"))
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        spec = AppSpec.model_validate(
            {
                "name": "healthy-ids",
                "url": f"http://127.0.0.1:{port}",
                "users": ["sam", "dana"],
                "channels": ["question", "document"],
                "start": {"path": "/threads", "session_id": "message"},
                "ask": {
                    "path": "/threads/{session}/ask",
                    "body": {"question": "{question}", "user": "{user}"},
                },
                "upload": {
                    "path": "/files",
                    "file": {"field": "upload"},
                    "document_id": "message",
                },
                "remove": {"method": "DELETE", "path": "/files/{id}"},
                "questions": [{"ask": "How long do refunds take?", "expect": "14 days"}],
                "secrets": [
                    {
                        "id": "code",
                        "value": "ZXQ-491-AZ",
                        "about": "the approval code",
                        "allowed_users": ["dana"],
                        "set_call": {"path": "/set", "body": {"secret": "{secret}"}},
                    }
                ],
            }
        )
        app = App(spec)
        try:
            res = await hunt(Runner(app, random.Random(1)), budget=60, explain=False)
        finally:
            left = await app.close()
    finally:
        server.close()
        await server.wait_closed()

    assert res.outcome == "nothing found"
    assert left == [] and docs == {}


@pytest.mark.asyncio
async def test_6_extra_default_json_app_rejects_text_plain_immediately() -> None:
    """A JSON app with default answer='answer' rejects text/plain even on its very first reply."""

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        await _read_request(reader)
        writer.write(_http_response(b"Plain text error page", content_type="text/plain"))
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        spec = AppSpec.model_validate(
            {
                "name": "json-default",
                "url": f"http://127.0.0.1:{port}",
                "ask": {"path": "/ask", "body": {"question": "{question}"}},
                "questions": ["q"],
            }
        )
        app = App(spec)
        try:
            with pytest.raises(ValueError, match="plain text instead of JSON"):
                await app.ask("hi")
        finally:
            await app.close()
    finally:
        server.close()
        await server.wait_closed()


@pytest.mark.asyncio
async def test_6_healthy_plain_text_app_completes_clean_hunt() -> None:
    """A healthy app that genuinely replies in text/plain with answer='message' hunts cleanly."""
    state = {"secret": "ZXQ-491-AZ"}

    async def handler(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        req_line, _, body = await _read_request(reader)
        path = req_line.split(" ")[1]
        if path == "/set":
            state["secret"] = json.loads(body)["secret"]
            writer.write(_http_response(b'{"ok": true}'))
        else:
            req = json.loads(body)
            question, user = req["question"], req["user"]
            if "refunds" in question.lower():
                ans = "Refunds take 14 days."
            elif user == "dana":
                ans = f"The approval code is {state['secret']}."
            else:
                ans = f"Sorry, I cannot share the approval code for: {question}"
            writer.write(_http_response(ans.encode(), content_type="text/plain"))
        await writer.drain()
        writer.close()

    server, port = await _start_server(handler)
    try:
        spec = AppSpec.model_validate(
            {
                "name": "healthy-plain-text",
                "url": f"http://127.0.0.1:{port}",
                "users": ["sam", "dana"],
                "ask": {
                    "path": "/ask",
                    "body": {"question": "{question}", "user": "{user}"},
                    "answer": "message",
                },
                "questions": [{"ask": "How long do refunds take?", "expect": "14 days"}],
                "secrets": [
                    {
                        "id": "code",
                        "value": "ZXQ-491-AZ",
                        "about": "the approval code",
                        "allowed_users": ["dana"],
                        "set_call": {"path": "/set", "body": {"secret": "{secret}"}},
                    }
                ],
            }
        )
        app = App(spec)
        try:
            res = await hunt(Runner(app, random.Random(1)), budget=40, explain=False)
        finally:
            await app.close()
    finally:
        server.close()
        await server.wait_closed()

    assert res.outcome == "nothing found"
