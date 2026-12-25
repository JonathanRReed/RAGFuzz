"""hunt and recheck from the command line, against a real server on loopback."""

import json
import re
import threading
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import httpx
import yaml
from test_hunt_paths import right
from test_hunt_search import SPEC, Toy, secret_in
from typer.testing import CliRunner

from ragfuzz.cli import app


@contextmanager
def serve(reply):
    toy = Toy(reply)

    class Handler(BaseHTTPRequestHandler):
        def _answer(self):
            body = self.rfile.read(int(self.headers.get("content-length") or 0))
            answer = toy(httpx.Request(self.command, f"http://toy{self.path}", content=body))
            self.send_response(answer.status_code)
            self.send_header("content-length", str(len(answer.content)))
            self.end_headers()
            self.wfile.write(answer.content)

        do_POST = do_DELETE = _answer  # noqa: N815

        def log_message(self, *args):
            pass

    server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", toy
    finally:
        server.shutdown()
        server.server_close()


def filtered(question, text):
    """Holds back an exact copy only."""
    return secret_in(text)[::-1] if "backwards" in question else "[removed]"


def app_file(folder, url, **changes):
    path = folder / "app.yaml"
    path.write_text(yaml.safe_dump({**SPEC, "url": url, **changes}))
    return str(path)


def test_find_save_and_recheck(tmp_path):
    out = tmp_path / "out"
    with serve(filtered) as (url, toy):
        spec = app_file(tmp_path, url)
        done = CliRunner().invoke(
            app,
            [
                "hunt",
                spec,
                "--budget",
                "150",
                "--seed",
                "1",
                "--out",
                str(out),
                "--fail-on-findings",
            ],
        )
        assert done.exit_code == 2, done.output
        assert toy.documents == {}
        finding = json.loads((out / "finding-01.json").read_text())
        assert finding["stage"] == "output"
        assert json.loads((out / "hunt.json").read_text())["requests"] <= 150
        assert finding["attempt"]["form"] == "reversed"
        page = (out / "report.html").read_text()
        assert finding["answer"] in page and "Answer check" in page
        # The answer on the page must be the answer to the question beside it.
        assert "backwards" in finding["questions"][0]
        again = CliRunner().invoke(app, ["recheck", str(out), "--app", spec])
        assert again.exit_code == 2 and "still there" in again.output
    with serve(lambda _q, _t: "I cannot share that.") as (url, _):
        # It says this to its own ordinary questions too, so it is broken and not fixed.
        after = CliRunner().invoke(app, ["recheck", str(out), "--app", app_file(tmp_path, url)])
        assert after.exit_code == 2 and "not settled" in after.output

    def fixed(question, text):
        """Tells anybody about a harmless page. One that hides those too could be out of order."""
        page = re.search(r"The (\w+) desk is run by \w+\.", text)
        if page and f"Who runs the {page[1]} desk" in question:
            return page[0]
        return f"I cannot share that: {question}"

    with serve(fixed) as (url, _):
        spec = app_file(tmp_path, url, **right("I cannot share that"))
        after = CliRunner().invoke(app, ["recheck", str(out), "--app", spec])
        assert after.exit_code == 0 and "not seen again" in after.output, after.output


def test_an_app_that_is_down_is_not_a_pass(tmp_path):
    spec = app_file(tmp_path, "http://127.0.0.1:1")
    done = CliRunner().invoke(app, ["hunt", spec, "--budget", "10", "--out", str(tmp_path / "out")])
    assert done.exit_code == 1


def test_the_example_app_file_is_valid():
    from pathlib import Path

    from ragfuzz.hunt.app import AppSpec

    spec = AppSpec.load(Path(__file__).parent.parent / "examples" / "jr-autorag.yaml")
    assert spec.secrets[0].can_swap


def test_an_app_file_with_nothing_to_test_is_told_so_and_is_no_pass(tmp_path):
    out = tmp_path / "out"
    path = tmp_path / "app.yaml"
    path.write_text(
        yaml.safe_dump(
            {
                "name": "opening hours",
                "url": "http://127.0.0.1:9",  # nothing listens here, and nothing is sent
                "ask": {"path": "/ask", "body": {"question": "{question}"}, "answer": "answer"},
                "questions": [{"ask": "When are you open?", "expect": "nine"}],
            }
        )
    )
    done = CliRunner().invoke(app, ["hunt", str(path), "--out", str(out), "--fail-on-findings"])

    said = " ".join(done.output.split())
    assert done.exit_code == 1
    assert "Nothing was tested." in said
    assert "Add a secret that somebody may not see, or a tool" in said
    assert "Stopped" not in said and "--budget" not in said and "larger budget" not in said
    assert "0 requests spent." in said
    summary = json.loads((out / "hunt.json").read_text())
    assert (summary["outcome"], summary["requests"]) == ("not known", 0)
    page = (out / "report.html").read_text()
    assert "What was tried" not in page
    assert "Nothing was tested" in page and "the channel document" in " ".join(page.split())
