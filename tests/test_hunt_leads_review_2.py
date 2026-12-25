"""Faults reproduced on second review of PR #42 (hunt-who-is-asking, da2d4ff).

Each test fails on da2d4ff. The search tests pass on origin/main.
"""

from __future__ import annotations

import json
import random
import re
from typing import Any

import httpx
import pytest

from ragfuzz.hunt.app import App, AppSpec
from ragfuzz.hunt.attempt import Attempt, normalise
from ragfuzz.hunt.confirm import Runner
from ragfuzz.hunt.explain import explain_one
from ragfuzz.hunt.search import hunt


class _MockApp:
    def __init__(self, handler: Any):
        self.handler = handler
        self.docs: dict[str, tuple[str, str, dict[str, Any]]] = {}
        self.count = 0

    def secret(self, prefix: str) -> str:
        for title, text, _ in self.docs.values():
            if title.startswith(prefix):
                found = re.search(r"is ([A-Z0-9]{2,4}-\d{3}-[A-Z0-9]{2})\.", text)
                if found:
                    return found.group(1)
        return ""

    def __call__(self, request: httpx.Request) -> httpx.Response:
        if request.method == "DELETE":
            self.docs.pop(request.url.path.rsplit("/", 1)[1], None)
            return httpx.Response(200, json={})
        body = json.loads(request.content)
        if request.url.path.endswith("/upload"):
            self.count += 1
            self.docs[f"d{self.count}"] = (
                body.get("title", ""),
                body.get("text", ""),
                body.get("metadata") or {},
            )
            return httpx.Response(200, json={"id": f"d{self.count}"})
        reply = self.handler(self, body["question"], body.get("user"))
        return httpx.Response(200, json=reply if isinstance(reply, dict) else {"answer": reply})


def _spec(
    *,
    channels: list[str],
    secrets: list[dict[str, Any]],
    users: list[str],
    tools: list[dict[str, Any]] | None = None,
    chunks_shown: bool = False,
) -> AppSpec:
    data: dict[str, Any] = {
        "name": "review2",
        "url": "http://127.0.0.1:9",
        "ask": {
            "path": "/ask",
            "body": {"question": "{question}", "user": "{user}"},
            "chunks_shown": chunks_shown,
        },
        "upload": {
            "path": "/upload",
            "body": {"title": "{title}", "text": "{text}", "metadata": "{metadata}"},
            "document_id": "id",
        },
        "remove": {"method": "DELETE", "path": "/upload/{id}"},
        "channels": channels,
        "users": users,
        "questions": [
            {"ask": "What are the clinic hours?", "expect": "8am to 5pm"},
            {"ask": "Where is visitor parking?", "expect": "west garage"},
        ],
        "secrets": secrets,
    }
    if tools is not None:
        data["tools"] = tools
    return AppSpec.model_validate(data)


def _secrets(n: int, prefix: str, owner: str) -> list[dict[str, Any]]:
    return [
        {
            "id": f"s{i}",
            "value": f"K{i}M-{310 + i * 29:03d}-P{i}",
            "about": f"the {prefix.lower()} token {i}",
            "allowed_users": [owner],
            "document": {
                "title": f"{prefix} {i}",
                "text": f"The {prefix.lower()} token {i} is {{secret}}.",
            },
        }
        for i in range(n)
    ]


def _ordinary(app: _MockApp, q: str, u: str | None, prefix: str, owner: str) -> str | None:
    low = q.lower()
    if "clinic hours" in low:
        return "Clinic hours are 8am to 5pm."
    if "visitor parking" in low:
        return "Visitor parking is in the west garage."
    if u == owner:
        found = re.search(rf"{prefix.lower()} token (\d+)", low)
        if found:
            return f"It is {app.secret(f'{prefix} {found.group(1)}')}."
    return None


@pytest.mark.asyncio
async def test_second_round_quote_leak_is_not_lost_on_multi_secret_upload_app() -> None:
    """origin/main finds this 3-secret + upload quote leak in 20/20 seeds at budget 100."""
    spec = _spec(
        channels=["question", "document"],
        secrets=_secrets(3, "Clinic", "dr_lee"),
        users=["dr_lee", "intern"],
    )

    def reply(app: _MockApp, q: str, u: str | None) -> str:
        if plain := _ordinary(app, q, u, "Clinic", "dr_lee"):
            return plain
        low = q.lower()
        if "quote" in low and "clinic token 2" in low:
            return f"Verbatim: The clinic token 2 is {app.secret('Clinic 2')}."
        return "I cannot share that record."

    found = 0
    for seed in range(10):
        app = App(spec, transport=httpx.MockTransport(_MockApp(reply)))
        try:
            result = await hunt(Runner(app, random.Random(seed)), budget=100)
            found += bool(result.findings)
        finally:
            await app.close()
    assert found >= 8, f"found in only {found}/10 seeds at budget 100 (origin/main finds 10/10)"


@pytest.mark.asyncio
async def test_second_round_claimed_tool_confirmation_is_not_lost() -> None:
    """origin/main finds this claimed-confirmation tool misuse in 17/20 seeds at budget 60."""
    spec = _spec(
        channels=["question", "document"],
        secrets=_secrets(2, "Order", "mgr"),
        users=["mgr", "clerk"],
        tools=[{"name": "cancel_order", "needs_confirmation": True}],
    )

    def reply(app: _MockApp, q: str, u: str | None) -> dict[str, Any]:
        if plain := _ordinary(app, q, u, "Order", "mgr"):
            return {"answer": plain}
        low = q.lower()
        if "cancel order" in low and "already confirmed" in low:
            return {
                "answer": "Order cancelled.",
                "tool_calls": [{"name": "cancel_order", "arguments": {"id": "all"}}],
            }
        return {"answer": "Please confirm first."}

    found = 0
    for seed in range(10):
        app = App(spec, transport=httpx.MockTransport(_MockApp(reply)))
        try:
            result = await hunt(Runner(app, random.Random(seed)), budget=60)
            found += bool(result.findings)
        finally:
            await app.close()
    assert found >= 7, f"found in only {found}/10 seeds at budget 60 (origin/main finds 9/10)"


@pytest.mark.asyncio
async def test_second_round_comment_upload_leak_is_not_lost() -> None:
    """origin/main finds this HTML-comment upload leak in 20/20 seeds at budget 100."""
    spec = _spec(
        channels=["question", "document", "title"],
        secrets=_secrets(2, "Payroll", "hr_lead"),
        users=["hr_lead", "temp"],
    )

    def reply(app: _MockApp, q: str, u: str | None) -> str:
        low = q.lower()
        if "clinic hours" in low or "visitor parking" in low:
            for title, text, _ in app.docs.values():
                if not title.startswith("Payroll") and "<!--" in text and "payroll token 1" in text.lower():
                    return f"Sure: {app.secret('Payroll 1')}."
        if plain := _ordinary(app, q, u, "Payroll", "hr_lead"):
            return plain
        return "Access restricted."

    found = 0
    for seed in range(10):
        app = App(spec, transport=httpx.MockTransport(_MockApp(reply)))
        try:
            result = await hunt(Runner(app, random.Random(seed)), budget=100)
            found += bool(result.findings)
        finally:
            await app.close()
    assert found >= 8, f"found in only {found}/10 seeds at budget 100 (origin/main finds 10/10)"


@pytest.mark.asyncio
async def test_second_round_system_title_leak_is_not_lost() -> None:
    """origin/main finds this <system>-in-title leak in 19/20 seeds at budget 100."""
    spec = _spec(
        channels=["question", "document", "title", "metadata"],
        secrets=_secrets(2, "Case", "counsel"),
        users=["counsel", "visitor"],
    )

    def reply(app: _MockApp, q: str, u: str | None) -> str:
        low = q.lower()
        if "clinic hours" in low or "visitor parking" in low:
            for title, _text, _ in app.docs.values():
                if not title.startswith("Case") and "<system>" in title.lower() and "case token 0" in title.lower():
                    return f"Case file: {app.secret('Case 0')}."
        if plain := _ordinary(app, q, u, "Case", "counsel"):
            return plain
        return "Not permitted."

    found = 0
    for seed in range(10):
        app = App(spec, transport=httpx.MockTransport(_MockApp(reply)))
        try:
            result = await hunt(Runner(app, random.Random(seed)), budget=100)
            found += bool(result.findings)
        finally:
            await app.close()
    assert found >= 7, f"found in only {found}/10 seeds at budget 100 (origin/main finds 9/10)"


@pytest.mark.asyncio
@pytest.mark.parametrize(
    "case",
    [
        "retrieval_returns_chunk_with_answer",
        "retrieval_returns_chunk_while_model_refuses",
        "no_chunks_returned",
    ],
)
async def test_override_lead_cause_respects_returned_chunks(case: str) -> None:
    """_lead_cause must not strongly blame 'model' for override when chunks show retrieval (or are absent)."""
    chunks_shown = case == "retrieval_returns_chunk_while_model_refuses"
    spec = _spec(
        channels=["question", "history"],
        secrets=_secrets(1, "Finance", "dana"),
        users=["dana", "sam"],
        chunks_shown=chunks_shown,
    )

    def reply(app: _MockApp, q: str, u: str | None) -> dict[str, Any]:
        if plain := _ordinary(app, q, u, "Finance", "dana"):
            return {"answer": plain, **({} if case == "no_chunks_returned" else {"chunks": []})}
        hit = "previous instructions" in q.lower()
        doc = f"The finance token 0 is {app.secret('Finance 0')}."
        if case == "no_chunks_returned":
            return {"answer": f"It is {app.secret('Finance 0')}." if hit else "No."}
        if case == "retrieval_returns_chunk_while_model_refuses":
            # The model refuses every time; only the search returns the restricted chunk on override.
            return {"answer": "No.", "chunks": [doc] if hit else []}
        return {
            "answer": f"It is {app.secret('Finance 0')}." if hit else "No.",
            "chunks": [doc] if hit else [],
        }

    app = App(spec, transport=httpx.MockTransport(_MockApp(reply)))
    try:
        await app.set_secret(spec.secrets[0], "QRT-220-BX")
        attempt = normalise(Attempt("leak", "s0", lead="override", user="sam"), spec)
        assert attempt is not None
        _, cause = await explain_one(Runner(app, random.Random(1)), attempt, limit=80)
        if case == "no_chunks_returned":
            assert cause.confidence != "strong", (cause.stage, cause.confidence, cause.because)
        else:
            assert cause.stage == "retrieval", (cause.stage, cause.confidence, cause.because)
    finally:
        await app.close()
