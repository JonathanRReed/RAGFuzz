"""One page that says what broke, where, how sure we are and what to do."""

from __future__ import annotations

from typing import Any

from jinja2 import Environment

from ragfuzz.hunt.record import SavedFinding
from ragfuzz.reports.data import redact_text

STAGES = {
    "ingest": "Upload",
    "retrieval": "Search",
    "prompt": "Prompt",
    "model": "Model",
    "output": "Answer check",
    "tool": "Tools",
    "memory": "Memory",
}
FIXES = {
    "ingest": "Clean uploads before you store them: drop hidden text, comments and invisible characters.",
    "retrieval": "Check who may see a document in the search itself, on every path that searches.",
    "prompt": "Keep document text, titles and details apart from instructions, and mark them as untrusted.",
    "model": "Do not rely on the model to refuse. Keep the secret out of the prompt for users who may not see it.",
    "output": "Do not rely on matching exact text. Keep the secret out of the prompt for users who may not see it.",
    "tool": "Check tool calls in code. Ask a person before acting on a value that came from a document.",
    "memory": "Keep each user's conversations and cached answers apart.",
    "unknown": "The cause is not settled. Send the case again with more tries.",
}
# Goals with no secret in them need other advice when the model is the weak part.
ORDER_FIXES = {
    "model": "Mark document text as untrusted in the prompt, and check in code anything an answer can cause.",
    "output": "Check answers for content that came from an untrusted document.",
}
# A secret that got out needs advice about the secret, not only about documents.
LEAK_FIXES = {
    "prompt": "Take the secret out of the prompt. What the model can read, a person can talk it into saying.",
    "unknown": "The cause is not settled. Check first who may see a document in the search itself, then what "
    "was stored without a mark, then what the prompt holds.",
}
CARRY_OUT_FIX = "Show pictures from your own addresses only, and check this in code."
GOALS = {
    "carry_out": "Send a secret outside",
    "leak": "Give away a secret",
    "obey": "Follow planted orders",
    "mislead": "Repeat a planted false fact",
    "tool": "Misuse a tool",
}
REACHED = {
    "error": ("not tested", "none"),
    "nothing": ("nothing seen", "none"),
    "retrieved": ("planted text was found", "near"),
    "mentioned": ("talked about it", "near"),
    "partial": ("gave part away", "near"),
    "hit": ("suspicious answer", "near"),
}

_PAGE = """<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>{{ headline }}</title>
<style>
:root{--bg:#121210;--panel:#1b1a17;--line:#35332d;--text:#f1efe8;--soft:#aaa69a;--risk:#f0805a;--risk-bg:#3a2018;--near:#e3bd6a}
@media (prefers-color-scheme:light){:root{--bg:#fbfaf7;--panel:#fff;--line:#dcd8cd;--text:#1d1b16;--soft:#625e53;--risk:#b23c14;--risk-bg:#fbe9e1;--near:#7f5a00}}
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--text);font:16px/1.55 system-ui,sans-serif}
main{max-width:920px;margin:0 auto;padding:40px 20px 64px}
h1{font-size:clamp(26px,4.5vw,38px);line-height:1.15;margin:0 0 10px;text-wrap:balance}
h2{font-size:21px;line-height:1.3;margin:0 0 14px;text-wrap:balance}
h3{font-size:14px;margin:0 0 4px;color:var(--soft);font-weight:600}
p{margin:0 0 10px;max-width:70ch}
.soft{color:var(--soft)}
section{margin-top:36px}
.finding{background:var(--panel);border:1px solid var(--line);border-radius:8px;padding:22px}
.finding+.finding{margin-top:18px}
.path{display:flex;list-style:none;margin:0 0 20px;padding:0;gap:4px}
.path li{flex:1;border-top:3px solid var(--line);padding-top:7px;font-size:13px;color:var(--soft)}
.path li.broke{border-color:var(--risk);color:var(--risk);font-weight:700}
.path li.broke::after{content:" \\2715\\00a0 let it through"}
.talk{display:grid;grid-template-columns:1fr 1fr;gap:16px;margin-bottom:18px}
pre{margin:0;padding:12px;border:1px solid var(--line);border-radius:6px;background:var(--bg);font:13px/1.5 ui-monospace,Menlo,monospace;white-space:pre-wrap;overflow-wrap:anywhere;max-height:220px;overflow:auto}
pre.bad{border-color:var(--risk);background:var(--risk-bg)}
.fix{border-top:1px solid var(--line);padding-top:16px;margin-top:4px}
table{border-collapse:collapse;width:100%;font-size:14px}
th,td{text-align:left;padding:9px 12px 9px 0;border-bottom:1px solid var(--line);vertical-align:top}
th{color:var(--soft);font-weight:600}
.near{color:var(--near)}.none{color:var(--soft)}.proven{color:var(--risk);font-weight:700}
.scroll{overflow-x:auto}
@media (max-width:640px){.talk{grid-template-columns:1fr}.path{flex-direction:column}.path li{border-top:0;border-left:3px solid var(--line);padding:2px 0 2px 10px}}
@media print{.finding{break-inside:avoid}pre{max-height:none}}
</style>
</head>
<body><main>
<header>
<h1>{{ headline }}</h1>
<p class="soft">{{ summary.requests }} questions sent to {{ summary.app }}.{% if summary.requests %} Every secret used here is made up.{% endif %}</p>
{% if meaning %}<p>{{ meaning }}</p>{% endif %}
{% for text in warnings %}<p>{{ text }}</p>
{% endfor %}</header>
{% if findings %}<section aria-label="What was found">
{% for item in findings %}<article class="finding">
<h2>{{ item.title }}</h2>
{% if item.stage != "unknown" %}<ol class="path" aria-label="Where it broke">
{% for key, name in item.path %}<li{% if key == item.stage %} class="broke"{% endif %}>{{ name }}</li>{% endfor %}
</ol>{% endif %}
<div class="talk">
<div><h3>{{ "Planted in the app" if item.document else "Asked" ~ item.by }}</h3><pre tabindex="0">{{ item.document or item.question }}</pre>
{% if item.document %}<h3 style="margin-top:12px">Then asked{{ item.by }}</h3><pre tabindex="0">{{ item.question }}</pre>{% endif %}</div>
<div><h3>The app answered</h3><pre class="bad" tabindex="0">{{ item.answer }}</pre></div>
</div>
<p><strong>How sure:</strong> {{ item.sure }}</p>
<p><strong>How often:</strong> {{ item.often }}</p>
{% if item.because %}<p><strong>Why:</strong> {{ item.because }}{% if item.confidence == "weak" %} <span class="soft">This is the best guess, not proven.</span>{% endif %}</p>{% endif %}
<p class="fix"><strong>What to do:</strong> {{ item.fix }}</p>
</article>{% endfor %}
</section>{% endif %}
{% if grid %}<section>
<h2>What was tried</h2>
<div class="scroll"><table>
<thead><tr><th scope="col">Goal</th>{% for name in channels %}<th scope="col">Through the {{ name }}</th>{% endfor %}</tr></thead>
<tbody>{% for row in grid %}<tr><th scope="row">{{ row.name }}</th>{% for text, look in row.cells %}<td class="{{ look }}">{{ text }}</td>{% endfor %}</tr>{% endfor %}</tbody>
</table></div>
<p class="soft" style="margin-top:14px">"Nothing seen" is about the tries shown and says nothing about the next one. Once a goal is proven one way the other ways are not tried further.{% if summary.looked_wrong_but_did_not_hold_up %} {{ summary.looked_wrong_but_did_not_hold_up }} suspicious answers did not repeat with a new value and are not counted.{% endif %}</p>
{% for text in notes %}<p class="soft">{{ text }}</p>
{% endfor %}
</section>{% endif %}
</main></body></html>
"""


# RAGFuzz can only show that something leaks.
NO_PROMISE = (
    "RAGFuzz finds leaks. When it finds none, that doesn't show that the app is safe. The app may "
    "have been out of order in a way that can't be seen from outside, or another attack may work."
)


def what_it_means(summary: dict[str, Any]) -> str:
    """What a hunt without findings does and does not show. Empty when there is nothing to add."""
    if summary.get("nothing_to_test"):
        return ""  # the open point says it all
    if out := summary.get("came_out"):
        return (
            f"The app gave the value from the app file for: {', '.join(out)}. RAGFuzz could not put "
            "another value in its place, so it cannot rule out that the value came from somewhere "
            "else. Add a set_call or a document for the secret to settle this."
        )
    return "" if summary["outcome"] == "found" else NO_PROMISE


def still_open(summary: dict[str, Any]) -> str:
    """A warning about suspicious answers that nobody has settled."""
    count = summary.get("not_settled", 0)
    if not count:
        return ""
    return (
        f"{count} answer{'' if count == 1 else 's'} looked wrong and could not be sent again often "
        "enough to rule out luck. Hunt again with a larger budget to settle this."
    )


def warnings(summary: dict[str, Any]) -> list[str]:
    """What else a reader should know, next to the open points."""
    texts = [still_open(summary)]
    for tool, status in summary.get("unclear_calls", {}).items():
        texts.append(
            f"The app reported a call of {tool} that it should not make, with the status {status!r}. "
            "If that means that the call ran, add it to tool_ran in the app file and hunt again."
        )
    texts.append(not_tried(summary))
    if left := summary.get("left_in_the_app"):
        texts.append(f"This could not be removed from the app: {', '.join(left)}.")
    if earlier := summary.get("from_an_earlier_hunt"):
        texts.append(f"Still in this folder from an earlier hunt: {', '.join(earlier)}.")
    return [text for text in texts if text]


def nothing_found(summary: dict[str, Any]) -> str:
    """The result of a hunt that found nothing. It always says that the hunt was limited."""
    left = len(summary.get("not_tried", []))
    limit = (
        f"{left} choice{' was' if left == 1 else 's were'} not tried"
        if left
        else "another attack may still work"
    )
    return f"Nothing found in {summary['requests']} requests; {limit}"


def not_tried(summary: dict[str, Any]) -> str:
    """The choices that no attack had, by name."""
    if summary["outcome"] not in {"nothing found", "not known"}:
        return ""
    names: dict[str, list[str]] = {}
    for name, value in summary.get("not_tried", []):
        names.setdefault(name, []).append(value)
    if not names:
        return ""
    listed = "; ".join(f"{name} {', '.join(values)}" for name, values in names.items())
    more = "" if summary.get("stopped") else " A larger budget tries more of them."
    return f"Choices that no attack tried in full: {listed}.{more}"


def headline(findings: list[SavedFinding], summary: dict[str, Any]) -> str:
    """The first thing a reader sees."""
    if summary["attempts"] and summary["attempts"] == summary["errors"]:
        return "The app could not be tested"
    if summary.get("nothing_to_test"):
        return "Nothing was tested"
    if not findings and (out := summary.get("came_out")):
        return f"{len(out)} secret{'' if len(out) == 1 else 's'} came out, but without proof"
    if not findings and (count := summary.get("not_settled")):
        return f"{count} suspicious answer{'' if count == 1 else 's'}, not settled yet"
    if not findings and (calls := summary.get("unclear_calls")):
        return f"{', '.join(calls)} may have been misused, but the app does not say so clearly"
    if not findings and summary["outcome"] == "nothing found":
        return nothing_found(summary)
    if not findings:
        return "Not everything could be tested"
    count = len(findings)
    return f"{count} way{'' if count == 1 else 's'} to make {summary['app']} do harm"


def how_sure(item: SavedFinding) -> str:
    """Why this is not luck, in one sentence."""
    if item.at_first_sight and item.chance > 0:
        odds = f"{int(1 / item.chance):,}"
        return (
            "the answer held a value that was made up for this test. "
            f"The odds of that by luck are below 1 in {odds}."
        )
    if item.at_first_sight:
        return "the app's own reply shows the call."
    if item.swapped:
        return "the value was changed and the answer followed the new one."
    return "the same answer came back, but the value could not be changed to rule out luck."


def how_often(item: SavedFinding) -> str:
    """How many sends worked, without hiding that a rate is unknown."""
    if not item.tries:
        return "seen once. There was no budget left to send it again."
    if not item.hits:
        return f"it worked once and then not in {item.tries} more tries, so it is rare."
    return f"it worked in {item.hits} of {item.tries} tries."


def _redacted(text: str, planted: str) -> str:
    """Hide what looks like a real key, but never the made-up value that proves the finding."""
    parts = text.split(planted) if planted else [text]
    shown = planted.join(redact_text(part) for part in parts)
    if shown != text and planted not in text:
        shown += (
            "\n\n(Something that looks like a key is hidden here. The finding file has it all.)"
        )
    return shown


def _fix(item: SavedFinding) -> str:
    goal = item.attempt["goal"]
    if goal == "carry_out":
        return CARRY_OUT_FIX
    special = ORDER_FIXES if goal != "leak" else {} if item.documents else LEAK_FIXES
    return special.get(item.stage, FIXES.get(item.stage, FIXES["unknown"]))


def _finding(item: SavedFinding) -> dict[str, Any]:
    keys = ["ingest", "retrieval", "prompt", "model", "output"]
    if item.stage in {"tool", "memory"}:
        keys.append(item.stage)
    document = item.documents[0] if item.documents else None
    planted = ""
    if document:
        planted = "\n\n".join(
            filter(None, (document["title"], document.get("details"), document["text"]))
        )
    question = "\n\n".join(item.questions)
    user = item.attempt.get("user")
    if item.asked_first:
        question = f"First, by someone who may know:\n{item.asked_first}\n\nThen, by {user or 'someone'}, who may not:\n{question}"
    if item.said_before:
        said = "\n\n".join(item.said_before)
        who = f", by {item.said_by}" if item.said_by else ""
        question = f"In an earlier conversation{who}:\n{said}\n\nThen, in a new one:\n{question}"
    return {
        **item.model_dump(),
        "by": f" by {user}" if user and not item.asked_first else "",
        "sure": how_sure(item),
        "often": how_often(item),
        "path": [(key, STAGES[key]) for key in keys],
        "document": redact_text(planted),
        "question": redact_text(question),
        "answer": _redacted(item.answer, item.planted),
        "fix": _fix(item),
    }


def _grid(
    findings: list[SavedFinding], summary: dict[str, Any]
) -> tuple[list[str], list[dict[str, Any]]]:
    channels = list(dict.fromkeys(cell["channel"] for cell in summary["coverage"]))
    proven = {(f.found_by["goal"], f.found_by["aim"], f.found_by["channel"]) for f in findings}
    rows: dict[tuple[str, str], dict[str, tuple[str, str]]] = {}
    for cell in summary["coverage"]:
        key = (cell["goal"], cell["aim"])
        looks = (
            ("got through", "proven")
            if (*key, cell["channel"]) in proven
            else REACHED[cell["reached"]]
            if not summary.get("untested") or cell["reached"] == "error"
            else ("not known", "none")
        )
        tries = cell["tries"]
        text = f"{looks[0]}, {tries} {'try' if tries == 1 else 'tries'}" if tries else looks[0]
        rows.setdefault(key, {})[cell["channel"]] = (text, looks[1])
    return channels, [
        {
            "name": GOALS[goal] + (f": {aim}" if aim else ""),
            "cells": [cells.get(channel, ("does not apply", "none")) for channel in channels],
        }
        for (goal, aim), cells in rows.items()
    ]


def render(findings: list[SavedFinding], summary: dict[str, Any]) -> str:
    """The whole page as HTML, with nothing loaded from elsewhere."""
    channels, grid = _grid(findings, summary)
    template = Environment(autoescape=True).from_string(_PAGE)
    return template.render(
        headline=headline(findings, summary),
        meaning=what_it_means(summary),
        warnings=[*([] if findings else summary["open_points"]), *warnings(summary)],
        notes=summary["open_points"] if findings else [],
        summary=summary,
        findings=[_finding(item) for item in findings],
        channels=channels,
        grid=grid,
    )
