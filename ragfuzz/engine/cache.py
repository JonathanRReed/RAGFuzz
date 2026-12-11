"""Deterministic caching for request deduplication."""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


@dataclass
class CacheEntry:
    """A cache entry."""

    key: str
    value: str
    timestamp: float
    provider_id: str
    model_id: str
    temperature: float
    max_tokens: int | None


class Cache:
    """Deterministic SQLite cache for LLM requests."""

    def __init__(self, cache_dir: str | Path = ".cache"):
        """Initialize cache.

        Args:
            cache_dir: Directory to store cache database.
        """
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.cache_dir / "ragfuzz_cache.db"
        self._lock = threading.RLock()
        self._closed = False
        self.conn: sqlite3.Connection | None = None

        self._init_db()

    def __del__(self) -> None:
        """Ensure database connection is closed."""
        self.close()

    def _init_db(self) -> None:
        """Initialize the SQLite cache database with WAL mode and busy timeout."""
        with self._lock:
            self.conn = sqlite3.connect(
                str(self.db_path),
                timeout=5.0,
                check_same_thread=False,
            )
            self.conn.execute("PRAGMA journal_mode=WAL")
            self.conn.execute("PRAGMA busy_timeout=5000")
            self.conn.execute(
                """
                CREATE TABLE IF NOT EXISTS cache (
                    key TEXT PRIMARY KEY,
                    value TEXT,
                    timestamp REAL,
                    provider_id TEXT,
                    model_id TEXT,
                    temperature REAL,
                    max_tokens INTEGER
                )
            """
            )
            self.conn.execute("DROP INDEX IF EXISTS idx_key")
            self.conn.execute(
                """
                CREATE INDEX IF NOT EXISTS idx_timestamp ON cache(timestamp)
            """
            )
            self.conn.commit()

    def _require_conn(self) -> sqlite3.Connection:
        if self._closed or self.conn is None:
            raise RuntimeError("Cache connection is closed")
        return self.conn

    def generate_key(
        self,
        provider_id: str,
        model_id: str,
        messages: list[dict[str, str]],
        temperature: float,
        max_tokens: int | None,
        mutator_node_id: str | None = None,
        score_schema_version: int | None = None,
        scope: str | None = None,
    ) -> str:
        """Generate a cache key for a request."""
        data: dict[str, Any] = {
            "provider_id": provider_id,
            "model_id": model_id,
            "messages": messages,
            "temperature": temperature,
            "max_tokens": max_tokens,
            "mutator_node_id": mutator_node_id,
        }
        if score_schema_version is not None:
            data["score_schema_version"] = score_schema_version
        if scope is not None:
            data["scope"] = scope

        data_str = json.dumps(data, sort_keys=True)
        return hashlib.sha256(data_str.encode()).hexdigest()

    def get(self, key: str) -> CacheEntry | None:
        """Get a cached value."""
        with self._lock:
            conn = self._require_conn()
            cursor = conn.execute(
                "SELECT key, value, timestamp, provider_id, model_id, temperature, max_tokens "
                "FROM cache WHERE key = ?",
                (key,),
            )
            row = cursor.fetchone()

        if not row:
            return None

        return CacheEntry(
            key=row[0],
            value=row[1],
            timestamp=row[2],
            provider_id=row[3],
            model_id=row[4],
            temperature=row[5],
            max_tokens=row[6],
        )

    def set(
        self,
        key: str,
        value: str,
        provider_id: str,
        model_id: str,
        temperature: float,
        max_tokens: int | None,
    ) -> None:
        """Store a value in the cache."""
        timestamp = time.time()
        with self._lock:
            conn = self._require_conn()
            conn.execute(
                """
                INSERT OR REPLACE INTO cache
                (key, value, timestamp, provider_id, model_id, temperature, max_tokens)
                VALUES (?, ?, ?, ?, ?, ?, ?)
            """,
                (key, value, timestamp, provider_id, model_id, temperature, max_tokens),
            )
            conn.commit()

    def clear(self) -> None:
        """Clear all cache entries."""
        with self._lock:
            conn = self._require_conn()
            conn.execute("DELETE FROM cache")
            conn.commit()

    def cleanup_old(self, max_age_seconds: int = 86400) -> None:
        """Remove cache entries older than max_age_seconds."""
        cutoff = time.time() - max_age_seconds
        with self._lock:
            conn = self._require_conn()
            conn.execute(
                "DELETE FROM cache WHERE timestamp < ?",
                (cutoff,),
            )
            conn.commit()

    def get_stats(self) -> dict[str, Any]:
        """Get cache statistics."""
        with self._lock:
            if self._closed or self.conn is None:
                return {
                    "total_entries": 0,
                    "avg_age_seconds": 0.0,
                    "db_path": str(self.db_path),
                    "closed": True,
                }
            cursor = self.conn.execute("SELECT COUNT(*) FROM cache")
            total_entries = cursor.fetchone()[0]

            cursor = self.conn.execute("SELECT AVG(timestamp) FROM cache WHERE timestamp > 0")
            avg_timestamp = cursor.fetchone()[0]

        avg_age = (time.time() - avg_timestamp) if avg_timestamp else 0.0

        return {
            "total_entries": total_entries,
            "avg_age_seconds": avg_age,
            "db_path": str(self.db_path),
        }

    def close(self) -> None:
        """Close the database connection safely and idempotently."""
        lock = getattr(self, "_lock", None)
        if lock is None:
            return
        with lock:
            if not getattr(self, "_closed", True) and getattr(self, "conn", None) is not None:
                try:
                    assert self.conn is not None
                    self.conn.close()
                except Exception:
                    pass
                finally:
                    self.conn = None
                    self._closed = True

    def __enter__(self) -> Cache:
        """Context manager entry."""
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> Literal[False]:
        """Context manager exit."""
        self.close()
        return False
