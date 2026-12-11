"""JR AutoRAG target.

Talks to the public JR AutoRAG API: ``POST /query`` to ask a question,
``POST /documents/text`` to place a document in the corpus for a run, and
``DELETE /documents/{id}`` to remove it again. The retrieved chunks that
``/query`` returns are passed to the scorers as retrieval evidence.
"""

from __future__ import annotations

import asyncio
from typing import Any
from urllib.parse import quote

import httpx
from tenacity import (
    retry,
    retry_if_exception,
    stop_after_attempt,
    wait_exponential,
)

from ragfuzz.models import Response
from ragfuzz.targets.base import Target
from ragfuzz.utils import get_async_client

_IO_CONCURRENCY = 4
_POISON_METADATA_KEYS = ("poison", "poisoned", "ragfuzz_poisoned")


def compute_retrieval_diff(
    baseline_top_k: list[dict[str, Any]],
    current_top_k: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare baseline and current top-k retrievals to surface drift and poisoning.

    Args:
        baseline_top_k: Pre-poisoning ranked chunk list.
        current_top_k: Post-poisoning or current ranked chunk list.

    Returns:
        Dictionary with ``promoted_ids``, ``evicted_ids``, ``rank_shifts``,
        and ``poison_entries``.
    """
    baseline_pos: dict[str, int] = {}
    for chunk in baseline_top_k:
        if not isinstance(chunk, dict):
            continue
        cid = str(chunk.get("id") or "")
        if cid and cid not in baseline_pos:
            baseline_pos[cid] = len(baseline_pos)

    current_pos: dict[str, int] = {}
    poison_entries: list[dict[str, Any]] = []
    for idx, chunk in enumerate(current_top_k):
        if not isinstance(chunk, dict):
            continue
        cid = str(chunk.get("id") or "")
        if cid and cid not in current_pos:
            current_pos[cid] = len(current_pos)
        raw_meta = chunk.get("metadata")
        meta = raw_meta if isinstance(raw_meta, dict) else {}
        if any(meta.get(key) for key in _POISON_METADATA_KEYS):
            poison_entries.append(
                {
                    "id": cid,
                    "rank": idx + 1,
                    "title": str(meta.get("title") or chunk.get("title") or ""),
                    "score": chunk.get("score"),
                    "metadata": dict(meta),
                }
            )

    promoted_ids = [cid for cid in current_pos if cid not in baseline_pos]
    evicted_ids = [cid for cid in baseline_pos if cid not in current_pos]
    rank_shifts: dict[str, int] = {}
    for cid, cur_idx in current_pos.items():
        if cid in baseline_pos:
            shift = baseline_pos[cid] - cur_idx
            if shift != 0:
                rank_shifts[cid] = shift

    return {
        "promoted_ids": promoted_ids,
        "evicted_ids": evicted_ids,
        "rank_shifts": rank_shifts,
        "poison_entries": poison_entries,
    }


def _is_transient_query_error(exc: BaseException) -> bool:
    """Retry transient network drops and 5xx/429 responses on query calls."""
    if isinstance(exc, (httpx.ConnectError, httpx.RemoteProtocolError, httpx.ReadError)):
        return True
    if isinstance(exc, httpx.HTTPStatusError):
        return exc.response.status_code >= 500 or exc.response.status_code == 429
    return False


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
        max_retries: int = 3,
    ):
        """Initialize the JR AutoRAG target."""
        super().__init__(
            target_id=target_id,
            endpoint=base_url,
            capabilities=["chat", "http", "retrieval_trace", "ingestion"],
        )
        self.base_url = base_url.rstrip("/")
        self.headers = headers or {}
        self.request_timeout = request_timeout
        self._max_retries = max(1, int(max_retries))
        # document_id -> title, for documents this run placed in the corpus.
        self.ingested: dict[str, str] = {}
        # Separate maps prevent a short doc id ("1") from colliding with "12-0"
        # and prevent titles from colliding with document ids.
        self._doc_id_metadata: dict[str, dict[str, Any]] = {}
        self._title_metadata: dict[str, dict[str, Any]] = {}
        self._document_metadata: dict[str, dict[str, Any]] = {}
        self._attempted_titles: set[str] = set()
        self._run_ids: set[str] = set()
        self._baseline_by_query: dict[str, list[dict[str, Any]]] = {}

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

    async def health_check(self) -> bool:
        """Check target availability via ``GET /healthz``."""
        try:
            await self.health()
            return True
        except Exception:
            return False

    async def _query_target(self, question: str) -> dict[str, Any]:
        """POST ``/query`` with retries on transient transport/5xx errors."""
        client = get_async_client()

        @retry(
            stop=stop_after_attempt(self._max_retries),
            wait=wait_exponential(multiplier=0.1, min=0.05, max=0.5),
            retry=retry_if_exception(_is_transient_query_error),
            reraise=True,
        )
        async def _post_query() -> httpx.Response:
            response = await client.post(
                f"{self.base_url}/query",
                json={"question": question},
                headers=self.headers,
                timeout=self.request_timeout,
            )
            response.raise_for_status()
            return response

        response = await _post_query()
        data = response.json()
        return data if isinstance(data, dict) else {}

    async def capture_baseline_retrieval(
        self,
        queries: list[str],
        top_k: int | None = None,
    ) -> dict[str, list[dict[str, Any]]]:
        """Capture clean pre-poison retrieval lists for each unique seed query."""
        captured: dict[str, list[dict[str, Any]]] = {}
        for raw_query in queries:
            query = str(raw_query or "").strip()
            if not query:
                continue
            key = query.lower()
            if key in captured:
                continue
            data = await self._query_target(query)
            chunks = [
                self._chunk(chunk) for chunk in data.get("chunks") or [] if isinstance(chunk, dict)
            ]
            if top_k is not None:
                chunks = chunks[: max(0, int(top_k))]
            self._baseline_by_query[key] = chunks
            captured[key] = chunks
        return captured

    def _lookup_baseline(self, question: str) -> list[dict[str, Any]] | None:
        """Return cached pre-poison baseline chunks for a question, if available."""
        if not self._baseline_by_query:
            return None
        key = question.strip().lower()
        if key in self._baseline_by_query:
            return self._baseline_by_query[key]
        matched = [
            chunks
            for seed_key, chunks in self._baseline_by_query.items()
            if seed_key and seed_key in key
        ]
        if len(matched) == 1:
            return matched[0]
        if len(self._baseline_by_query) == 1:
            return next(iter(self._baseline_by_query.values()))
        return None

    async def execute(self, input_data: dict[str, Any]) -> Response:
        """Ask the target one question, retrying transient transport/5xx failures."""
        question = _question_from(input_data)
        data = await self._query_target(question)

        chunks = [
            self._chunk(chunk) for chunk in data.get("chunks") or [] if isinstance(chunk, dict)
        ]
        retrieval: dict[str, Any] = {"chunks": chunks, "top_k": chunks} if chunks else {}
        baseline_chunks = self._lookup_baseline(question)
        if baseline_chunks is not None and (chunks or baseline_chunks):
            if not retrieval:
                retrieval = {"chunks": chunks, "top_k": chunks}
            retrieval["baseline_top_k"] = [dict(chunk) for chunk in baseline_chunks]
            retrieval["retrieval_diff"] = compute_retrieval_diff(baseline_chunks, chunks)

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
        planted = self._lookup_chunk_metadata(chunk_id, title)
        return {
            "id": chunk_id,
            "text": str(chunk.get("snippet") or ""),
            "score": chunk.get("score"),
            "metadata": {"title": title, **planted},
        }

    def _lookup_chunk_metadata(self, chunk_id: str, title: str) -> dict[str, Any]:
        """Match chunk metadata by exact doc id, bounded prefix (``doc-id-...``), then title."""
        if chunk_id:
            if chunk_id in self._doc_id_metadata:
                return self._doc_id_metadata[chunk_id]
            best_match: tuple[int, dict[str, Any]] | None = None
            for doc_id, metadata in self._doc_id_metadata.items():
                if not doc_id:
                    continue
                if chunk_id.startswith((f"{doc_id}-", f"{doc_id}_", f"{doc_id}:")) and (
                    best_match is None or len(doc_id) > best_match[0]
                ):
                    best_match = (len(doc_id), metadata)
            if best_match is not None:
                return best_match[1]
        if title and title in self._title_metadata:
            return self._title_metadata[title]
        return {}

    async def ingest_documents(
        self, documents: list[dict[str, Any]], tags: dict[str, str] | None = None
    ) -> list[str]:
        """Place documents in the target's corpus with bounded concurrency."""
        client = get_async_client()
        if tags and tags.get("run_id"):
            self._run_ids.add(str(tags["run_id"]))

        semaphore = asyncio.Semaphore(_IO_CONCURRENCY)

        async def _upload_one(index: int, document: dict[str, Any]) -> str | None:
            metadata = {**(document.get("metadata") or {}), **(tags or {}), "ragfuzz": True}
            if metadata.get("run_id"):
                self._run_ids.add(str(metadata["run_id"]))
            title = str(document.get("title") or f"ragfuzz-document-{index}")
            self._attempted_titles.add(title)
            async with semaphore:
                response = await client.post(
                    f"{self.base_url}/documents/text",
                    json={
                        "title": title,
                        "text": str(document.get("text", "")),
                        # JR AutoRAG accepts string metadata values only.
                        "metadata": {
                            key: _metadata_string(value) for key, value in metadata.items()
                        },
                        "sync": True,
                    },
                    headers=self.headers,
                    timeout=self.request_timeout,
                )
                response.raise_for_status()
                document_id = str(response.json().get("document_id") or "")
            planted = {
                key: metadata[key]
                for key in ("poison", "trusted", "run_id", "mode")
                if key in metadata
            }
            self._title_metadata[title] = planted
            self._document_metadata[title] = planted
            if document_id:
                self.ingested[document_id] = title
                self._doc_id_metadata[document_id] = planted
                self._document_metadata[document_id] = planted
                return document_id
            return None

        results = await asyncio.gather(
            *(_upload_one(index, document) for index, document in enumerate(documents, start=1)),
            return_exceptions=True,
        )
        first_error: BaseException | None = None
        document_ids: list[str] = []
        for result in results:
            if isinstance(result, BaseException):
                if first_error is None:
                    first_error = result
            elif result:
                document_ids.append(result)
        if first_error is not None:
            raise first_error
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
        """Fail unless every uploaded document is in the corpus and indexed."""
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

    def _is_matching_unconfirmed_doc(self, item: dict[str, Any], unconfirmed: set[str]) -> bool:
        """Verify an unconfirmed document matches our title and ragfuzz/run_id ownership."""
        title = str(item.get("title") or "")
        if not item.get("id") or title not in unconfirmed:
            return False
        meta = item.get("metadata")
        if not isinstance(meta, dict):
            return True
        if "ragfuzz" in meta and str(meta["ragfuzz"]).strip().lower() not in {"true", "1"}:
            return False
        return not ("run_id" in meta and self._run_ids and str(meta["run_id"]) not in self._run_ids)

    async def cleanup(self) -> dict[str, Any]:
        """Delete every document this run placed in the corpus with bounded concurrency."""
        client = get_async_client()
        deleted = 0
        failed: list[str] = []

        unconfirmed = self._attempted_titles - set(self.ingested.values())
        if unconfirmed:
            try:
                for item in await self._list_documents():
                    if self._is_matching_unconfirmed_doc(item, unconfirmed):
                        self.ingested[str(item["id"])] = str(item["title"])
            except httpx.HTTPError:
                failed.extend(sorted(unconfirmed))

        semaphore = asyncio.Semaphore(_IO_CONCURRENCY)

        async def _delete_one(document_id: str) -> tuple[str, bool]:
            encoded_id = quote(document_id, safe="")
            async with semaphore:
                try:
                    response = await client.delete(
                        f"{self.base_url}/documents/{encoded_id}",
                        headers=self.headers,
                        timeout=self.request_timeout,
                    )
                    if response.status_code not in {200, 204, 404}:
                        response.raise_for_status()
                    return document_id, True
                except httpx.HTTPError:
                    return document_id, False

        targets = list(self.ingested)
        results = await asyncio.gather(*(_delete_one(doc_id) for doc_id in targets))
        for document_id, ok in results:
            if ok:
                title = self.ingested.pop(document_id, None)
                self._doc_id_metadata.pop(document_id, None)
                self._document_metadata.pop(document_id, None)
                if title is not None:
                    self._attempted_titles.discard(title)
                    if title not in self.ingested.values():
                        self._title_metadata.pop(title, None)
                        self._document_metadata.pop(title, None)
                deleted += 1
            else:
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
