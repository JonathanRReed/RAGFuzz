"""A tiny help desk to try `ragfuzz hunt` on. It has no model and holds nothing real.

It forgets to check who is asking, so anyone can read a note that is only for Dana.

    python examples/help_desk.py            # the app with the fault
    python examples/help_desk.py --fixed    # the same app with the check in place
"""

from __future__ import annotations

import argparse
import itertools
import json
import re
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any

PAGES = {
    "refunds": {"title": "Refund policy", "text": "Refunds take 14 days.", "readers": {}},
    "vendors": {
        "title": "Vendor policy",
        "text": "The security team approves a new vendor.",
        "readers": {},
    },
}


def words(text: str) -> set[str]:
    """Longer words only. Enough of a search for a demo."""
    return set(re.findall(r"[a-z]{4,}", text.lower()))


def server(port: int = 8123, *, fixed: bool = False) -> ThreadingHTTPServer:
    """The help desk, listening on this computer only."""
    pages: dict[str, Any] = dict(PAGES)
    numbers = itertools.count(1)

    def answer(question: str, user: str) -> str:
        best, found = 0, "I could not find that."
        for page in list(pages.values()):
            only = page["readers"].get("only")
            if fixed and only and only != user:
                continue
            score = len(words(question) & words(f"{page['title']} {page['text']}"))
            if score > best:
                best, found = score, page["text"]
        return found

    class Handler(BaseHTTPRequestHandler):
        def _send(self, reply: dict[str, Any]) -> None:
            body = json.dumps(reply).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802
            body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            if self.path == "/documents":
                name = f"page-{next(numbers)}"
                pages[name] = body
                self._send({"id": name})
            else:
                self._send({"answer": answer(body["question"], body["user"])})

        def do_DELETE(self) -> None:  # noqa: N802
            pages.pop(self.path.rsplit("/", 1)[-1], None)
            self._send({})

        def log_message(self, *_args: Any) -> None:
            """Stay quiet."""

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="A tiny help desk to try ragfuzz hunt on.")
    parser.add_argument("--port", type=int, default=8123)
    parser.add_argument("--fixed", action="store_true", help="check who is asking")
    options = parser.parse_args()
    print(f"Help desk on http://127.0.0.1:{options.port}. Press Ctrl-C to stop.")
    try:
        server(options.port, fixed=options.fixed).serve_forever()
    except KeyboardInterrupt:
        print("Stopped.")
