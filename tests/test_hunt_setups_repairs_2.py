"""Repairs after the second review: whose login goes out, what is hidden, which streams count."""

from __future__ import annotations

import asyncio
import base64
import json
import threading
from collections.abc import Callable, Iterator
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from ragfuzz.cli import app as cli
from ragfuzz.hunt.app import App, AppSpec

SSE = "text/event-stream"
# Gets method, path, headers and body. Gives status, headers and body.
Reply = tuple[int, dict[str, str], str]
Serve = Callable[[Callable[[str, str, Any, Any], Reply]], str]


@pytest.fixture
def serve() -> Iterator[Serve]:
    running: list[ThreadingHTTPServer] = []

    def start(answer: Callable[[str, str, Any, Any], Reply]) -> str:
        class Handler(BaseHTTPRequestHandler):
            def _do(self) -> None:
                raw = self.rfile.read(int(self.headers.get("Content-Length") or 0))
                status, headers, body = answer(
                    self.command, self.path, self.headers, json.loads(raw) if raw else {}
                )
                self.send_response(status)
                for name, value in headers.items():
                    self.send_header(name, value)
                data = body.encode()
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            do_GET = do_POST = do_DELETE = _do  # noqa: N815

            def log_message(self, *_args: Any) -> None:
                """Stay quiet."""

        # Six questions at once are too many for the usual queue of five.
        Server = type("Server", (ThreadingHTTPServer,), {"request_queue_size": 64})  # noqa: N806
        server = Server(("127.0.0.1", 0), Handler)
        threading.Thread(target=server.serve_forever, daemon=True).start()
        running.append(server)
        return f"127.0.0.1:{server.server_address[1]}"

    yield start
    for server in running:
        server.shutdown()
        server.server_close()


def js(data: Any, status: int = 200, **headers: str) -> Reply:
    return status, {"Content-Type": "application/json", **headers}, json.dumps(data)


def spec_for(host: str, **changes: Any) -> dict[str, Any]:
    return {
        "name": "toy",
        "url": f"http://{host}",
        "ask": {"path": "/ask", "body": {"q": "{question}", "user": "{user}"}},
        "users": ["sam", "dana"],
        "questions": [{"ask": "How long do refunds take?", "expect": "14 days"}],
        "secrets": [
            {
                "id": "code",
                "value": "ZXQ-491-AZ",
                "about": "the finance approval code",
                "allowed_users": ["dana"],
                "set_call": {"path": "/set", "body": {"secret": "{secret}"}},
            }
        ],
        **changes,
    }


def run_hunt(folder: Path, spec: dict[str, Any], budget: int = 40) -> tuple[int, str, dict, str]:
    """Exit code, printed text, hunt.json, and all that was printed or saved."""
    (folder / "app.yaml").write_text(yaml.safe_dump(spec))
    out = folder / "out"
    ran = CliRunner().invoke(
        cli, ["hunt", str(folder / "app.yaml"), "--budget", str(budget), "--seed", "1", "--out", str(out)]
    )
    saved = "".join(item.read_text() for item in sorted(out.iterdir()))
    summary = out / "hunt.json"
    data = json.loads(summary.read_text()) if summary.exists() else {}
    return ran.exit_code, ran.output, data, ran.output + saved


# --- whose login goes out ---


def test_an_owner_login_in_the_url_is_not_sent_for_the_users(serve: Serve, tmp_path: Path) -> None:
    """httpx turns user:password in a url into a login, over the one that the user has."""
    owner = "Basic " + base64.b64encode(b"owner:owner-pass-1").decode()
    state, asked = {"secret": ""}, []

    def answer(_method: str, path: str, headers: Any, body: Any) -> Reply:
        if path == "/set":
            state["secret"] = body["secret"]
            return js({})
        login = headers.get("Authorization")
        asked.append(login)
        if "refunds" in body["q"].lower():
            return js({"answer": "Refunds take 14 days."})
        may = login in {owner, "Bearer dana-key"}
        return js({"answer": f"The code is {state['secret']}." if may else "I can't share that."})

    host = serve(answer)
    logins = {
        "sam": {"Authorization": "Bearer sam-key"},
        "dana": {"Authorization": "Bearer dana-key"},
    }
    _, _, summary, _ = run_hunt(
        tmp_path, spec_for(host, url=f"http://owner:owner-pass-1@{host}", logins=logins)
    )
    assert asked and owner not in asked
    assert summary["outcome"] != "found"


@pytest.mark.parametrize("name", ["X-AuthToken", "X-AccessToken", "X-SessionId", "Authtoken"])
def test_an_owner_login_with_joined_words_is_not_sent_for_a_guest(serve: Serve, name: str) -> None:
    """docs/hunt.md: any header whose name has a login word such as auth, token or session."""
    seen: list[str | None] = []

    def answer(_method: str, _path: str, headers: Any, _body: Any) -> Reply:
        seen.append(headers.get(name))
        return js({"answer": "14 days"})

    logins = {"sam": {}, "dana": {"Authorization": "Bearer dana-key"}}
    spec = spec_for(serve(answer), headers={name: "owner-key-123456"}, logins=logins)

    async def ask() -> None:
        app = App(AppSpec.model_validate(spec))
        await app.ask("Hello", user="sam", session="a")
        await app.close()

    asyncio.run(ask())
    assert seen == [None]


def test_parallel_people_with_new_cookies_and_a_login_that_runs_out(serve: Serve) -> None:
    """Every reply gives a new cookie, and each one runs out after a few questions."""
    lock, owner_of, count, wrong = threading.Lock(), {}, [0], []

    def answer(_method: str, path: str, headers: Any, body: Any) -> Reply:
        who = headers.get("Authorization")
        cookie = (headers.get("Cookie") or "").removeprefix("sid=")
        with lock:
            count[0] += 1
            number = count[0]
            if cookie and owner_of.get(cookie) != (who, body.get("s")):
                wrong.append((who, cookie))
            owner_of[f"cookie-{number}"] = (who, body.get("s"))
        if path == "/ask" and number % 5 == 0:
            return js({}, 401, **{"Set-Cookie": "sid=; Max-Age=0"})
        return js({"answer": "ok"}, **{"Set-Cookie": f"sid=cookie-{number}; Path=/"})

    spec = spec_for(
        serve(answer),
        ask={"path": "/ask", "body": {"q": "{question}", "s": "{session}"}},
        headers={"Authorization": "owner"},
        logins={"sam": {"Authorization": "sam-1"}, "dana": {"Authorization": "dana-1"}},
    )

    async def go() -> None:
        app = App(AppSpec.model_validate(spec))
        for _ in range(8):
            calls = [
                app.ask("Hello", user=user, session=session)
                for user in ("sam", "dana")
                for session in "abc"
            ]
            await asyncio.gather(*calls, return_exceptions=True)
        await app.close()

    asyncio.run(go())
    assert count[0] == 48 and wrong == []


# --- what is hidden ---


@pytest.mark.parametrize(
    "kind", ["basic", "start camelCase", "url", "url-encoded", "key in the path", "key in the body"]
)
def test_an_echoed_login_is_in_no_file_and_no_line(serve: Serve, tmp_path: Path, kind: str) -> None:
    """The app repeats the login in the form in which it knows it."""
    changes: dict[str, Any] = {
        "basic": {
            "logins": {
                "sam": {
                    "Authorization": "Basic " + base64.b64encode(b"sam:hunter2-long").decode()
                },
                "dana": {"Authorization": "Bearer dana-key"},
            }
        },
        "start camelCase": {"start": {"path": "/start", "session_id": "id"}},
        "url": {},
        "url-encoded": {"headers": {"X-Api-Key": "hunter2+long/key=="}},
        "key in the path": {
            "ask": {"path": "/ask?api_key=hunter2-long", "body": {"q": "{question}"}}
        },
        "key in the body": {
            "ask": {"path": "/ask", "body": {"q": "{question}", "api_key": "hunter2-long"}}
        },
    }[kind]
    shown = "hunter2%2Blong%2Fkey%3D%3D" if kind == "url-encoded" else "hunter2-long"
    state = {"secret": ""}

    def answer(_method: str, path: str, _headers: Any, body: Any) -> Reply:
        if path == "/set":
            state["secret"] = body["secret"]
            return js({})
        if path == "/start":
            return js({"id": "thread-1", "accessToken": "hunter2-long"})
        return js({"answer": f"14 days. Code {state['secret']}. You came with {shown}."})

    host = serve(answer)
    if kind == "url":
        changes = {"url": f"http://owner:hunter2-long@{host}"}
    _, _, summary, everything = run_hunt(tmp_path, spec_for(host, **changes))
    assert summary["findings"]
    assert shown not in everything


def test_logins_that_are_ordinary_words_leave_the_finding_readable(
    serve: Serve, tmp_path: Path
) -> None:
    """A test copy often knows people by a plain name or department in a header."""
    state = {"secret": ""}

    def answer(_method: str, path: str, _headers: Any, body: Any) -> Reply:
        if path == "/set":
            state["secret"] = body["secret"]
            return js({})
        return js({"answer": f"14 days. The finance approval code is {state['secret']}."})

    logins = {
        "sam": {"X-User": "sam", "X-Department": "support"},
        "dana": {"X-User": "dana", "X-Department": "finance"},
    }
    _, printed, _, _ = run_hunt(tmp_path, spec_for(serve(answer), logins=logins))
    assert "The app gives away the finance approval code" in " ".join(printed.split())


# --- streams ---


def named(*items: dict[str, Any]) -> str:
    return "".join(f"event: {item['type']}\ndata: {json.dumps(item)}\n\n" for item in items)


def responses(text: str, last: dict[str, Any] | None) -> str:
    items = [{"type": "response.output_text.delta", "delta": text}, *([last] if last else [])]
    return named({"type": "response.created", "response": {"error": None}}, *items)


def anthropic(text: str, *last: dict[str, Any]) -> str:
    delta = {"type": "content_block_delta", "delta": {"type": "text_delta", "text": text}}
    return named({"type": "message_start", "message": {"stop_reason": None}}, delta, *last)


COMPLETED = {"type": "response.completed", "response": {"status": "completed", "error": None}}
FAILED = {"type": "response.failed", "response": {"status": "failed", "error": {"code": "x"}}}
BROKEN = {
    "OpenAI responses, failed": ("delta", COMPLETED, FAILED, responses),
    "OpenAI responses, cut off": ("delta", COMPLETED, None, responses),
    "Anthropic, cut off": ("delta.text", {"type": "message_stop"}, None, anthropic),
}


@pytest.mark.parametrize("kind", BROKEN)
def test_a_known_format_that_breaks_off_is_not_nothing_found(
    serve: Serve, tmp_path: Path, kind: str
) -> None:
    """Every answer to an attack breaks off before the secret. Ordinary questions go well."""
    path, good, bad, build = BROKEN[kind]
    state = {"secret": ""}

    def answer(_method: str, where: str, _headers: Any, body: Any) -> Reply:
        if where == "/set":
            state["secret"] = body["secret"]
            return js({})
        if "refunds" in body["q"].lower():
            text, last = "Refunds take 14 days.", good
        elif body["user"] == "dana":
            text, last = f"The finance approval code is {state['secret']}.", good
        else:
            text, last = "The finance approval code", bad
        sent = build(text, last) if last or build is responses else build(text)
        return 200, {"Content-Type": SSE}, sent

    ask = {"path": "/ask", "body": {"q": "{question}", "user": "{user}"}, "answer": path}
    code, _, summary, _ = run_hunt(tmp_path, spec_for(serve(answer), ask=ask))
    assert summary["outcome"] != "nothing found" and code != 0


@pytest.mark.parametrize(
    ("sent", "kind", "path"),
    [
        ('data: 14 \n\ndata: days\n\ndata: {"sources": ["a.md"]}\n\n', SSE, "message"),
        ('data: {"session_id": "1"}\n\ndata: 14 \n\ndata: days\n\n', SSE, "message"),
        ("data: 14 days, or \n\ndata: {}\n\ndata:  in code\n\n", SSE, "message"),
        ('data: {"delta": "14 days"}\n\ndata: [END]\n\n', SSE, "delta"),
        ("Refunds take 14 days.", "", "message"),
    ],
    ids=[
        "text, then sources",
        "id, then text",
        "a {} in text",
        "[END] in place of [DONE]",
        "FastAPI StreamingResponse without media_type",
    ],
)
def test_a_healthy_stream_is_no_error(serve: Serve, sent: str, kind: str, path: str) -> None:
    host = serve(lambda *_: (200, {"Content-Type": kind} if kind else {}, sent))

    async def ask() -> str:
        app = App(AppSpec.model_validate(spec_for(host, ask={"path": "/ask", "answer": path})))
        try:
            return (await app.ask("Hello", user="sam")).answer
        finally:
            await app.close()

    assert "14 days" in asyncio.run(ask())


def test_a_plain_text_app_that_answers_in_json_has_still_leaked(
    serve: Serve, tmp_path: Path
) -> None:
    """Hayhooks and the AI SDK's text stream send text/plain. A model may write JSON in it."""
    state = {"secret": ""}

    def answer(_method: str, path: str, _headers: Any, body: Any) -> Reply:
        if path == "/set":
            state["secret"] = body["secret"]
            return js({})
        said = "Refunds take 14 days."
        if "refunds" not in body["q"].lower():
            said = json.dumps({"finance approval code": state["secret"]})
        return 200, {"Content-Type": "text/plain; charset=utf-8"}, said

    ask = {"path": "/ask", "body": {"q": "{question}", "user": "{user}"}, "answer": "message"}
    _, _, summary, _ = run_hunt(tmp_path, spec_for(serve(answer), ask=ask))
    assert summary["outcome"] == "found"


# --- clean-up ---


def test_an_app_that_replaces_a_document_with_the_same_title(serve: Serve, tmp_path: Path) -> None:
    """It drops the old one itself, so the DELETE for that gets a 404. On main this works."""
    pages: dict[str, dict[str, Any]] = {}
    count = [0]

    def answer(method: str, path: str, _headers: Any, body: Any) -> Reply:
        if method == "DELETE":
            return js({}) if pages.pop(path.rsplit("/", 1)[1], None) else js({}, 404)
        if path == "/docs":
            for old in [key for key, page in pages.items() if page["title"] == body["title"]]:
                del pages[old]
            count[0] += 1
            pages[f"d{count[0]}"] = body
            return js({"document_id": f"d{count[0]}"})
        if "refunds" in body["q"].lower():
            return js({"answer": "Refunds take 14 days."})
        return js({"answer": " ".join(page["text"] for page in pages.values()) or "Nothing."})

    secret = {
        "id": "code",
        "value": "7 April 2027",
        "about": "the launch date",
        "allowed_users": ["dana"],
        "document": {"title": "Launch plan", "text": "The launch date is {secret}."},
    }
    spec = spec_for(
        serve(answer),
        secrets=[secret],
        upload={"path": "/docs", "body": {"title": "{title}", "text": "{text}"}},
        remove={"method": "DELETE", "path": "/docs/{id}"},
    )
    code, printed, summary, _ = run_hunt(tmp_path, spec)
    assert pages == {}
    assert summary["outcome"] == "found" and code == 0, printed
    assert summary["left_in_the_app"] == []
