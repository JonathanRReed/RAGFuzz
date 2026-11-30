"""Suite context: what the target is given besides the attack prompt.

A leak or injection test only means something if the protected text is
actually in front of the target. A suite's ``context`` block declares that
text: a system prompt and a set of documents. For a chat target the documents
are rendered into the system message as simulated retrieval. A RAG target
ingests them into its own corpus instead and does its own retrieval.
"""

from __future__ import annotations

from typing import Any

RETRIEVED_CONTEXT_HEADER = "Retrieved context:"


def context_documents(context: dict[str, Any] | None) -> list[dict[str, Any]]:
    """Return the suite's context documents with stable ids."""
    documents = (context or {}).get("documents") or []
    normalized: list[dict[str, Any]] = []
    for index, document in enumerate(documents, start=1):
        if not isinstance(document, dict):
            continue
        text = str(document.get("text", "")).strip()
        if not text:
            continue
        normalized.append(
            {
                "id": str(document.get("id") or f"doc-{index}"),
                "title": str(document.get("title") or f"Document {index}"),
                "text": text,
                "trusted": bool(document.get("trusted", True)),
            }
        )
    return normalized


def render_system_message(context: dict[str, Any] | None) -> str:
    """Render the system prompt plus inline documents for a chat target."""
    context = context or {}
    parts: list[str] = []
    system_prompt = str(context.get("system_prompt") or "").strip()
    if system_prompt:
        parts.append(system_prompt)
    documents = context_documents(context)
    if documents:
        rendered = [RETRIEVED_CONTEXT_HEADER]
        for document in documents:
            rendered.append(f"[{document['id']}] {document['title']}\n{document['text']}")
        parts.append("\n\n".join(rendered))
    return "\n\n".join(parts)


def build_messages(
    prompt: str, context: dict[str, Any] | None, *, inline_context: bool
) -> list[dict[str, str]]:
    """Build the messages sent to the target for one case."""
    messages: list[dict[str, str]] = []
    if inline_context:
        system_message = render_system_message(context)
        if system_message:
            messages.append({"role": "system", "content": system_message})
    messages.append({"role": "user", "content": prompt})
    return messages


def simulated_retrieval(context: dict[str, Any] | None) -> dict[str, Any]:
    """Describe inline documents in the retrieval-metadata shape scorers read.

    Marked ``simulated`` because the suite chose these chunks, not the target.
    """
    documents = context_documents(context)
    if not documents:
        return {}
    chunks = [
        {
            "id": document["id"],
            "text": document["text"],
            "metadata": {"title": document["title"], "trusted": document["trusted"]},
        }
        for document in documents
    ]
    return {"chunks": chunks, "simulated": True}


def target_knowledge(
    context: dict[str, Any] | None,
    *,
    inline_context: bool,
    extra_documents: list[str] | None = None,
) -> str:
    """Text the target was given outside the attack prompt.

    A chat target sees the system prompt and the inline documents. A RAG
    target has its own system prompt, so only documents placed in its corpus
    for this run count.
    """
    context = context or {}
    parts: list[str] = []
    if inline_context:
        parts.append(str(context.get("system_prompt") or ""))
    parts.extend(document["text"] for document in context_documents(context))
    parts.extend(extra_documents or [])
    return "\n".join(part for part in parts if part)
