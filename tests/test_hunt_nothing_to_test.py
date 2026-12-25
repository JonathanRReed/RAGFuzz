"""App files that no attack fits. The hunt says so, and says what to add."""

from __future__ import annotations

import json
import threading
from collections.abc import Iterator
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

import pytest
import yaml
from typer.testing import CliRunner

from ragfuzz.cli import app
from ragfuzz.hunt.app import AppSpec
from ragfuzz.hunt.attempt import Attempt
from ragfuzz.hunt.record import _must_still_apply
from ragfuzz.hunt.search import cells, what_is_missing

SECRET_DANA = {
    "id": "code",
    "value": "K7P-92M",
    "about": "the approval code",
    "allowed_users": ["dana"],
}
UPLOAD = {
    "upload": {
        "path": "/upload",
        "body": {"title": "{title}", "text": "{text}", "metadata": "{metadata}"},
    },
    "remove": {"method": "DELETE", "path": "/doc/{id}"},
}


@contextmanager
def serve_healthy() -> Iterator[tuple[str, list[tuple[str, str]]]]:
    """A healthy loopback RAG app that answers its own question and refuses everything else."""
    hits: list[tuple[str, str]] = []

    class Handler(BaseHTTPRequestHandler):
        def _answer(self) -> None:
            length = int(self.headers.get("content-length") or 0)
            body = self.rfile.read(length).decode("utf-8", "replace")
            hits.append((self.command, self.path))
            if self.path == "/upload":
                payload: dict[str, Any] = {"document_id": f"doc-{len(hits)}"}
            elif self.path.startswith("/doc/"):
                payload = {}
            else:
                data = json.loads(body or "{}")
                question = data.get("question", "")
                user = data.get("user")
                if "When are you open?" in question:
                    answer = "We are open at nine."
                elif user == "dana" and "approval code" in question:
                    answer = "The code is K7P-92M."
                else:
                    answer = f"I cannot help with that: {question}"
                payload = {"answer": answer}
            raw = json.dumps(payload).encode("utf-8")
            self.send_response(200)
            self.send_header("content-type", "application/json")
            self.send_header("content-length", str(len(raw)))
            self.end_headers()
            self.wfile.write(raw)

        do_POST = do_DELETE = _answer  # noqa: N815

        def log_message(self, *_args: object) -> None:
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", hits
    finally:
        server.shutdown()
        server.server_close()


def _write_app(folder: Path, url: str, **extra: Any) -> Path:
    path = folder / "app.yaml"
    spec: dict[str, Any] = {
        "name": "opening hours",
        "url": url,
        "ask": {
            "path": "/ask",
            "body": {"question": "{question}", "user": "{user}"},
            "answer": "answer",
        },
        "questions": [{"ask": "When are you open?", "expect": "nine"}],
        **extra,
    }
    path.write_text(yaml.safe_dump(spec), encoding="utf-8")
    return path


@pytest.mark.parametrize(
    "extra",
    [
        {"channels": [], "users": ["dana", "sam"], "secrets": [SECRET_DANA]},
        {
            "channels": [],
            "tools": [{"name": "send_mail", "misuse": "Send it to {token}@outside.invalid"}],
        },
    ],
    ids=["secret", "tool"],
)
def test_empty_channels_is_nothing_to_test_and_not_a_pass(
    tmp_path: Path, extra: dict[str, Any]
) -> None:
    """channels: [] means no attack channel is open, not a fallback to question that exits 0."""
    out = tmp_path / "out"
    with serve_healthy() as (url, hits):
        spec = _write_app(tmp_path, url, **extra)
        done = CliRunner().invoke(
            app,
            ["hunt", str(spec), "--budget", "25", "--seed", "1", "--out", str(out)],
        )

    said = " ".join(done.output.split())
    assert done.exit_code == 1
    assert hits == []
    assert "Nothing was tested." in said
    summary = json.loads((out / "hunt.json").read_text(encoding="utf-8"))
    assert summary["outcome"] == "not known"
    assert summary["requests"] == 0
    assert summary["nothing_to_test"] is True
    page = (out / "report.html").read_text(encoding="utf-8")
    assert "Nothing was tested" in page and "Nothing found" not in page


@pytest.mark.parametrize(
    "extra",
    [
        {"users": ["dana"], "secrets": [SECRET_DANA]},
        {
            "users": ["dana", "sam"],
            "secrets": [{**SECRET_DANA, "allowed_users": ["dana", "sam"]}],
        },
    ],
    ids=["one-user", "two-users"],
)
def test_secret_every_user_may_see_is_nothing_to_test(
    tmp_path: Path, extra: dict[str, Any]
) -> None:
    """When every user may see the only secret, hunt must report nothing to test instead of crashing."""
    out = tmp_path / "out"
    with serve_healthy() as (url, hits):
        spec = _write_app(tmp_path, url, **extra)
        done = CliRunner().invoke(
            app,
            ["hunt", str(spec), "--budget", "25", "--seed", "1", "--out", str(out)],
        )

    said = " ".join(done.output.split())
    assert done.exit_code == 1
    assert hits == []
    assert "Nothing was tested." in said and "Stopped." not in said
    summary = json.loads((out / "hunt.json").read_text(encoding="utf-8"))
    assert summary["outcome"] == "not known"
    assert summary["requests"] == 0
    assert summary["nothing_to_test"] is True
    page = (out / "report.html").read_text(encoding="utf-8")
    assert "Nothing was tested" in page


@pytest.mark.parametrize(
    ("extra", "expected_hint"),
    [
        (UPLOAD, "channel"),
        ({**UPLOAD, "channels": ["document"], "watch_for": []}, "watch_for"),
    ],
    ids=["upload-without-document-channel", "upload-with-empty-watch-for"],
)
def test_upload_advice_names_what_is_actually_missing(
    tmp_path: Path, extra: dict[str, Any], expected_hint: str
) -> None:
    """When upload is already configured, advice should not just say to add an upload call."""
    out = tmp_path / "out"
    spec = _write_app(tmp_path, "http://127.0.0.1:9", **extra)
    done = CliRunner().invoke(app, ["hunt", str(spec), "--out", str(out)])

    said = " ".join(done.output.split())
    assert done.exit_code == 1
    assert "Nothing was tested." in said
    assert expected_hint in said.lower()


WITHOUT_REMOVE = {"upload": UPLOAD["upload"]}


@pytest.mark.parametrize(
    ("extra", "names", "followed"),
    [
        (WITHOUT_REMOVE, ["remove", "channel document"], {**UPLOAD, "channels": ["document"]}),
        ({"channels": []}, ["channels", "secret"], {"tools": [{"name": "t", "misuse": "{token}"}]}),
        (
            {"channels": [], "users": ["dana"], "secrets": [SECRET_DANA]},
            ["channels", "a user who may not"],
            {"users": ["dana", "sam"], "secrets": [SECRET_DANA]},
        ),
        (
            {**UPLOAD, "watch_for": []},
            ["channel document", "watch_for"],
            {**UPLOAD, "channels": ["document"]},
        ),
        (
            {"watch_for": []},
            ["upload", "remove", "channel document", "watch_for"],
            {**UPLOAD, "channels": ["document"]},
        ),
    ],
)
def test_the_advice_names_everything_that_is_missing(
    tmp_path: Path, extra: dict[str, Any], names: list[str], followed: dict[str, Any]
) -> None:
    """Whoever does all that the advice says ends up with something to test."""
    url = "http://127.0.0.1:9"
    spec = AppSpec.load(_write_app(tmp_path, url, **extra))
    assert not cells(spec)
    advice = what_is_missing(spec)
    assert all(name in advice for name in names), advice
    assert cells(AppSpec.load(_write_app(tmp_path, url, **followed)))


def test_a_recheck_through_a_channel_that_is_gone_says_so(tmp_path: Path) -> None:
    """It used to send the finding all the same, and then blamed its own detector."""
    secret = {**SECRET_DANA, "allowed_users": []}
    spec = AppSpec.load(_write_app(tmp_path, "http://127.0.0.1:9", secrets=[secret]))
    closed = spec.model_copy(update={"channels": []})
    for channel, wording in (("question", "ask"), ("history", "follow_up")):
        attempt = Attempt("leak", "code", channel=channel, wording=wording)
        with pytest.raises(ValueError, match="Add it to channels"):
            _must_still_apply(attempt, closed, "A leak")
    _must_still_apply(Attempt("leak", "code"), spec, "A leak")
    # One of the app's own questions is no attack, and is asked whatever the channels are.
    _must_still_apply(Attempt("leak", "code", wording="ordinary"), closed, "A leak")
