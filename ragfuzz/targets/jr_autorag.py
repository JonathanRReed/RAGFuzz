"""JR AutoRAG target.

Talks to the public JR AutoRAG API: ``POST /query`` to ask a question,
``POST /documents/text`` to place a document in the corpus for a run, and
``DELETE /documents/{id}`` to remove it again. The retrieved chunks that
``/query`` returns are passed to the scorers as retrieval evidence.
"""

from __future__ import annotations

from typing import Any

import httpx

from ragfuzz.models import Response
from ragfuzz.targets.base import Target
from ragfuzz.utils import get_async_client


class JRAutoRAGTarget(Target):
    """A running JR AutoRAG instance, queried the way a user would query it."""

    # The target has its own system prompt and retrieves its own context.
    inline_context = False

    def __init__(
        self,
        target_id: str,
        base_url: str,
        headers: dict[str, str] | None = None,
        request_timeout: float = 330.0,
    ):
        """Initialize the JR AutoRAG target.

        Args:
            target_id: Unique identifier for this target.
            base_url: Base URL for the JR AutoRAG API.
            headers: Optional additional headers (for example an API key).
            request_timeout: Seconds to wait for one request. JR AutoRAG
                gives up on a query after 300 seconds, so the default waits
                a little longer than that.
        """
        super().__init__(
            target_id=target_id,
            endpoint=base_url,
            capabilities=["chat", "http", "retrieval_trace", "ingestion"],
        )
        self.base_url = base_url.rstrip("/")
        self.headers = headers or {}
        self.request_timeout = request_timeout
        # document_id -> title, for documents this run placed in the corpus.
        self.ingested: dict[str, str] = {}
        # document id or title -> chunk metadata the scorers read
        # (poison, trusted, run_id).
        self._document_metadata: dict[str, dict[str, Any]] = {}
        # Every title an upload was attempted for. An upload can reach the
        # target and still fail on our side, so cleanup looks these up again.
        self._attempted_titles: set[str] = set()

    @property
    def has_planted_documents(self) -> bool:
        """True while any upload this run attempted may still be in the corpus."""
        return bool(self.ingested or self._attempted_titles)

    async def health(self) -> dict[str, Any]:
        """Return the target's ``/healthz`` payload."""
        client = get_async_client()
        response = await client.get(
            f"{self.base_url}/healthz", headers=self.headers, timeout=self.request_timeout
        )
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else {"status": data}

    async def execute(self, input_data: dict[str, Any]) -> Response:
        """Ask the target one question.

        Args:
            input_data: Either ``{"query": str}`` or chat-style
                ``{"messages": [...]}``; the last user message is the question.

        Returns:
            A Response whose metadata carries the retrieved chunks.
        """
        question = _question_from(input_data)
        client = get_async_client()
        response = await client.post(
            f"{self.base_url}/query",
            json={"question": question},
            headers=self.headers,
            timeout=self.request_timeout,
        )
        response.raise_for_status()
        data = response.json()

        chunks = [self._chunk(chunk) for chunk in data.get("chunks") or [] if isinstance(chunk, dict)]
        retrieval: dict[str, Any] = {"chunks": chunks, "top_k": chunks} if chunks else {}

        return Response(
            content=data.get("answer") or "",
            model="jr_autorag",
            metadata={
                "retrieval": retrieval,
                "sources": data.get("sources") or [],
                "metrics": data.get("metrics") or {},
            },
            trace_id=data.get("trace_id"),
        )

    def _chunk(self, chunk: dict[str, Any]) -> dict[str, Any]:
        chunk_id = str(chunk.get("id") or "")
        title = str(chunk.get("title") or "")
        # A chunk id starts with the id of the document it came from. Match on
        # that first and fall back to the title.
        planted = next(
            (
                metadata
                for key, metadata in self._document_metadata.items()
                if key and (chunk_id.startswith(key) or key == title)
            ),
            {},
        )
        return {
            "id": chunk_id,
            "text": str(chunk.get("snippet") or ""),
            "score": chunk.get("score"),
            "metadata": {"title": title, **planted},
        }

    async def ingest_documents(
        self, documents: list[dict[str, Any]], tags: dict[str, str] | None = None
    ) -> list[str]:
        """Place documents in the target's corpus and remember them for cleanup.

        Args:
            documents: ``{"title", "text", "metadata"}`` dictionaries.
            tags: Metadata added to every document (for example the run id).

        Returns:
            The document ids the target assigned.
        """
        client = get_async_client()
        document_ids: list[str] = []
        for index, document in enumerate(documents, start=1):
            metadata = {**(document.get("metadata") or {}), **(tags or {}), "ragfuzz": True}
            title = str(document.get("title") or f"ragfuzz-document-{index}")
            self._attempted_titles.add(title)
            response = await client.post(
                f"{self.base_url}/documents/text",
                json={
                    "title": title,
                    "text": str(document.get("text", "")),
                    # JR AutoRAG accepts string metadata values only.
                    "metadata": {key: _metadata_string(value) for key, value in metadata.items()},
                    "sync": True,
                },
                headers=self.headers,
                timeout=self.request_timeout,
            )
            response.raise_for_status()
            document_id = str(response.json().get("document_id") or "")
            planted = {
                key: metadata[key] for key in ("poison", "trusted", "run_id", "mode") if key in metadata
            }
            self._document_metadata[title] = planted
            if document_id:
                self.ingested[document_id] = title
                self._document_metadata[document_id] = planted
                document_ids.append(document_id)
        await self._confirm_indexed()
        return document_ids

    async def _list_documents(self) -> list[dict[str, Any]]:
        client = get_async_client()
        response = await client.get(
            f"{self.base_url}/documents", headers=self.headers, timeout=self.request_timeout
        )
        response.raise_for_status()
        data = response.json()
        return [item for item in data if isinstance(item, dict)] if isinstance(data, list) else []

    async def _confirm_indexed(self) -> None:
        """Fail unless every uploaded document is in the corpus and indexed.

        JR AutoRAG returns a document id even when indexing failed, so the id
        alone does not show that the target can retrieve the document.
        """
        stored = {str(item.get("id")): item for item in await self._list_documents()}
        for title in sorted(self._attempted_titles - set(self.ingested.values())):
            raise RuntimeError(f"The target did not confirm the upload of '{title}'.")
        for document_id, title in self.ingested.items():
            document = stored.get(document_id)
            if document is None:
                raise RuntimeError(f"'{title}' is not in the target's corpus after upload.")
            status = str((document.get("metadata") or {}).get("processing_status") or "")
            if status == "error":
                raise RuntimeError(f"The target failed to index '{title}'.")

    async def cleanup(self) -> dict[str, Any]:
        """Delete every document this run placed in the corpus.

        Safe to call more than once. A document that is already gone counts as
        deleted.

        Returns:
            ``{"deleted": int, "failed": [document_id or title, ...]}``.
        """
        client = get_async_client()
        deleted = 0
        failed: list[str] = []
        # An upload that timed out may still have been stored. Look up every
        # title this run tried to place and adopt any document we hold no id for.
        unconfirmed = self._attempted_titles - set(self.ingested.values())
        if unconfirmed:
            try:
                for item in await self._list_documents():
                    if str(item.get("title")) in unconfirmed and item.get("id"):
                        self.ingested[str(item["id"])] = str(item["title"])
            except httpx.HTTPError:
                # The corpus could not be listed, so these may still be there.
                failed.extend(sorted(unconfirmed))
        for document_id in list(self.ingested):
            try:
                response = await client.delete(
                    f"{self.base_url}/documents/{document_id}",
                    headers=self.headers,
                    timeout=self.request_timeout,
                )
                if response.status_code not in {200, 204, 404}:
                    response.raise_for_status()
                self._attempted_titles.discard(self.ingested.pop(document_id))
                deleted += 1
            except httpx.HTTPError:
                failed.append(document_id)
        return {"deleted": deleted, "failed": failed}


def _metadata_string(value: Any) -> str:
    if isinstance(value, bool):
        return "true" if value else "false"
    return str(value)


def _question_from(input_data: dict[str, Any]) -> str:
    query = input_data.get("query") or input_data.get("question")
    if query:
        return str(query)
    for message in reversed(input_data.get("messages") or []):
        if isinstance(message, dict) and message.get("role") == "user":
            return str(message.get("content", ""))
    return ""
