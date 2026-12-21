"""Stage 3 Storage: Bounded LRU + Durable SQLite WAL Versioned Artifact Store.

Design invariants (WAL durability, bounded memory, atomic versioning):
- Externalizes large tool outputs out of the prompt context so active history
  carries only compact handles and bounded previews.
- Strictly enforces in-memory caps (``max_entries`` and ``max_memory_bytes``)
  via O(1) OrderedDict LRU eviction.
- Optional SQLite WAL persistence (``PRAGMA journal_mode=WAL``) guarantees
  atomic transactions, concurrent readers, and crash recovery across restarts.
- Resource versioning & invalidation: mutating or re-writing a ``resource_uri``
  atomically marks all prior artifact versions as ``is_stale=True``, eliminating
  stale-read contamination after file edits.
- Deterministic slicing: callers re-inspect artifacts by exact 1-based line
  range or dot-separated JSON path without re-injecting the whole payload.
"""

from __future__ import annotations

import hashlib
import json
import sqlite3
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ..core.config import ArtifactStoreConfig


@dataclass(frozen=True)
class ArtifactRecord:
    """Immutable metadata for a versioned externalized artifact."""

    artifact_id: str
    session_id: str
    resource_uri: str
    version: int
    content_hash: str
    content_kind: str
    char_len: int
    line_count: int
    created_at: float
    expires_at: float
    is_stale: bool = False
    metadata: Dict[str, Any] = field(default_factory=dict)

    def format_handle(self, preview_text: str = "") -> str:
        """Render a compact, prefix-friendly handle suitable for LLM context."""
        stale_tag = " STALE" if self.is_stale else ""
        uri_part = f" uri={self.resource_uri}" if self.resource_uri else ""
        head = (
            f"[ARTIFACT {self.artifact_id} v{self.version}{stale_tag}{uri_part} "
            f"kind={self.content_kind} lines={self.line_count} chars={self.char_len} "
            f"sha={self.content_hash[:12]}]"
        )
        if preview_text:
            return (
                f"{head}\nPreview:\n{preview_text}\n"
                f"(Use read_artifact_slice('{self.artifact_id}', start_line, end_line) "
                f"or read_json_path to inspect details.)"
            )
        return head


@dataclass(frozen=True)
class SliceResult:
    """Deterministic slice extracted from a stored artifact."""

    artifact_id: str
    version: int
    is_stale: bool
    start_line: int
    end_line: int
    total_lines: int
    content: str
    warning: str = ""


class VersionedArtifactStore:
    """Thread-safe, bounded-memory, optional SQLite-WAL versioned artifact store."""

    def __init__(self, config: Optional[ArtifactStoreConfig] = None) -> None:
        self.config = config or ArtifactStoreConfig()
        self._lock = threading.RLock()
        self._closed = False

        # In-memory bounded LRU: artifact_id -> (ArtifactRecord, payload_str, payload_bytes)
        self._cache: "OrderedDict[str, Tuple[ArtifactRecord, str, int]]" = OrderedDict()
        self._cache_bytes: int = 0

        # In-memory secondary index mirrored 1-to-1 with _cache (prevents stale RAM reads & leaks):
        # (session_id, resource_uri) -> set[artifact_id] currently resident in _cache
        self._uri_versions: Dict[Tuple[str, str], List[str]] = {}
        self._evictions: int = 0
        self._stale_invalidations: int = 0

        self._conn: Optional[sqlite3.Connection] = None
        if self.config.db_path is not None:
            self._init_sqlite(Path(self.config.db_path))

    def _init_sqlite(self, db_path: Path) -> None:
        db_path.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(
            str(db_path),
            timeout=15.0,
            check_same_thread=False,
            isolation_level=None,  # explicit BEGIN IMMEDIATE transactions
        )
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute(f"PRAGMA synchronous={self.config.wal_synchronous};")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA temp_store=MEMORY;")
        conn.execute(
            """
            CREATE TABLE IF NOT EXISTS artifacts (
                artifact_id TEXT PRIMARY KEY,
                session_id TEXT NOT NULL,
                resource_uri TEXT NOT NULL,
                version INTEGER NOT NULL,
                content_hash TEXT NOT NULL,
                content_kind TEXT NOT NULL,
                char_len INTEGER NOT NULL,
                line_count INTEGER NOT NULL,
                created_at REAL NOT NULL,
                expires_at REAL NOT NULL,
                is_stale INTEGER NOT NULL DEFAULT 0,
                metadata_json TEXT NOT NULL,
                payload TEXT NOT NULL
            );
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_artifacts_session_uri
            ON artifacts (session_id, resource_uri, version);
            """
        )
        conn.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_artifacts_expires
            ON artifacts (expires_at);
            """
        )
        self._conn = conn

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("VersionedArtifactStore is closed")

    def put(
        self,
        *,
        session_id: str,
        content: str,
        resource_uri: str = "",
        content_kind: str = "plain",
        metadata: Optional[Dict[str, Any]] = None,
        now: Optional[float] = None,
    ) -> ArtifactRecord:
        """Store an artifact idempotently, versioning & invalidating stale versions."""
        with self._lock:
            self._ensure_open()
            ts = time.time() if now is None else now
            expires_at = ts + self.config.ttl_seconds
            content_hash = hashlib.blake2b(
                content.encode("utf-8", errors="replace"), digest_size=16
            ).hexdigest()
            meta = dict(metadata) if metadata else {}

            # Check latest version for (session_id, resource_uri)
            latest = self._get_latest_record_locked(session_id, resource_uri) if resource_uri else None
            if (
                latest is not None
                and not latest.is_stale
                and latest.content_hash == content_hash
                and latest.expires_at > ts
            ):
                # Idempotent: identical content for same active resource -> reuse record
                self._cache_touch_locked(latest.artifact_id)
                return latest

            next_version = (latest.version + 1) if latest is not None else 1
            art_id = f"art:{content_hash[:12]}:v{next_version}"
            # Disambiguate if another session/URI collides on identical content_hash+version
            if self._exists_locked(art_id):
                salt = hashlib.blake2b(
                    f"{session_id}|{resource_uri}|{next_version}|{ts}".encode("utf-8"),
                    digest_size=4,
                ).hexdigest()
                art_id = f"art:{content_hash[:10]}_{salt}:v{next_version}"

            line_count = content.count("\n") + (1 if content else 0)
            record = ArtifactRecord(
                artifact_id=art_id,
                session_id=session_id,
                resource_uri=resource_uri,
                version=next_version,
                content_hash=content_hash,
                content_kind=content_kind,
                char_len=len(content),
                line_count=line_count,
                created_at=ts,
                expires_at=expires_at,
                is_stale=False,
                metadata=meta,
            )

            # Atomically mark older versions of this (session_id, resource_uri) stale
            if resource_uri:
                self._mark_uri_stale_locked(session_id, resource_uri, exclude_id=art_id)

            if self._conn is not None:
                self._conn.execute("BEGIN IMMEDIATE;")
                try:
                    if resource_uri:
                        self._conn.execute(
                            """
                            UPDATE artifacts
                            SET is_stale = 1
                            WHERE session_id = ? AND resource_uri = ? AND is_stale = 0
                            """,
                            (session_id, resource_uri),
                        )
                    self._conn.execute(
                        """
                        INSERT INTO artifacts (
                            artifact_id, session_id, resource_uri, version,
                            content_hash, content_kind, char_len, line_count,
                            created_at, expires_at, is_stale, metadata_json, payload
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, ?, ?)
                        """,
                        (
                            record.artifact_id,
                            record.session_id,
                            record.resource_uri,
                            record.version,
                            record.content_hash,
                            record.content_kind,
                            record.char_len,
                            record.line_count,
                            record.created_at,
                            record.expires_at,
                            json.dumps(record.metadata, sort_keys=True, ensure_ascii=False),
                            content,
                        ),
                    )
                    self._conn.execute("COMMIT;")
                except Exception:
                    self._conn.execute("ROLLBACK;")
                    raise

            self._cache_put_locked(record, content)
            return record

    def invalidate_resource(self, session_id: str, resource_uri: str) -> int:
        """Mark all stored artifact versions for (session_id, resource_uri) stale."""
        with self._lock:
            self._ensure_open()
            if not resource_uri:
                return 0
            count = self._mark_uri_stale_locked(session_id, resource_uri, exclude_id=None)
            if self._conn is not None:
                self._conn.execute("BEGIN IMMEDIATE;")
                try:
                    cur = self._conn.execute(
                        """
                        UPDATE artifacts
                        SET is_stale = 1
                        WHERE session_id = ? AND resource_uri = ? AND is_stale = 0
                        """,
                        (session_id, resource_uri),
                    )
                    count = max(count, cur.rowcount)
                    self._conn.execute("COMMIT;")
                except Exception:
                    self._conn.execute("ROLLBACK;")
                    raise
            self._stale_invalidations += count
            return count

    def get(
        self, artifact_id: str, *, now: Optional[float] = None
    ) -> Optional[Tuple[ArtifactRecord, str]]:
        """Retrieve ``(ArtifactRecord, full_payload)`` from LRU or WAL backing store."""
        with self._lock:
            self._ensure_open()
            ts = time.time() if now is None else now
            cached = self._cache.get(artifact_id)
            if cached is not None:
                rec, payload, _ = cached
                if rec.expires_at <= ts:
                    self._cache_delete_locked(artifact_id)
                    return None
                self._cache.move_to_end(artifact_id)
                return rec, payload

            if self._conn is not None:
                row = self._conn.execute(
                    """
                    SELECT artifact_id, session_id, resource_uri, version,
                           content_hash, content_kind, char_len, line_count,
                           created_at, expires_at, is_stale, metadata_json, payload
                    FROM artifacts
                    WHERE artifact_id = ?
                    """,
                    (artifact_id,),
                ).fetchone()
                if row is None:
                    return None
                rec = self._row_to_record(row[:12])
                payload = row[12]
                if rec.expires_at <= ts:
                    return None
                self._cache_put_locked(rec, payload)
                return rec, payload
            return None

    def read_slice(
        self,
        artifact_id: str,
        start_line: int = 1,
        end_line: int = 100,
        *,
        now: Optional[float] = None,
    ) -> Optional[SliceResult]:
        """Deterministically read 1-based inclusive line range ``[start_line, end_line]``."""
        if start_line < 1 or end_line < start_line:
            raise ValueError("Expected 1 <= start_line <= end_line")
        loaded = self.get(artifact_id, now=now)
        if loaded is None:
            return None
        rec, payload = loaded
        lines = payload.splitlines()
        total = len(lines)
        s_idx = min(start_line - 1, total)
        e_idx = min(end_line, total)
        sliced = "\n".join(lines[s_idx:e_idx])
        warn = (
            f"WARNING: {artifact_id} (v{rec.version}) is STALE because "
            f"{rec.resource_uri} was modified."
            if rec.is_stale
            else ""
        )
        return SliceResult(
            artifact_id=rec.artifact_id,
            version=rec.version,
            is_stale=rec.is_stale,
            start_line=start_line,
            end_line=e_idx,
            total_lines=total,
            content=sliced,
            warning=warn,
        )

    def read_json_path(
        self,
        artifact_id: str,
        path: str,
        *,
        now: Optional[float] = None,
    ) -> Optional[Tuple[ArtifactRecord, Any]]:
        """Extract a nested field by dot/index path (e.g. ``'items.0.total'``)."""
        loaded = self.get(artifact_id, now=now)
        if loaded is None:
            return None
        rec, payload = loaded
        cur: Any = json.loads(payload)
        if path.strip():
            for seg in path.split("."):
                if isinstance(cur, list):
                    idx = int(seg)
                    cur = cur[idx]
                elif isinstance(cur, dict):
                    cur = cur[seg]
                else:
                    raise KeyError(f"Cannot traverse segment {seg!r} on {type(cur).__name__}")
        return rec, cur

    def compact(self, *, now: Optional[float] = None, purge_stale: bool = False) -> Dict[str, int]:
        """Evict expired entries (and optionally stale versions) and checkpoint WAL."""
        with self._lock:
            self._ensure_open()
            ts = time.time() if now is None else now
            removed_mem = 0
            for aid in list(self._cache.keys()):
                rec, _, _ = self._cache[aid]
                if rec.expires_at <= ts or (purge_stale and rec.is_stale):
                    self._cache_delete_locked(aid)
                    removed_mem += 1

            removed_db = 0
            if self._conn is not None:
                self._conn.execute("BEGIN IMMEDIATE;")
                try:
                    if purge_stale:
                        cur = self._conn.execute(
                            "DELETE FROM artifacts WHERE expires_at <= ? OR is_stale = 1",
                            (ts,),
                        )
                    else:
                        cur = self._conn.execute(
                            "DELETE FROM artifacts WHERE expires_at <= ?",
                            (ts,),
                        )
                    removed_db = cur.rowcount
                    self._conn.execute("COMMIT;")
                except Exception:
                    self._conn.execute("ROLLBACK;")
                    raise
                self._conn.execute("PRAGMA wal_checkpoint(TRUNCATE);")

            return {"removed_memory": removed_mem, "removed_disk": removed_db}

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            disk_count = 0
            if self._conn is not None and not self._closed:
                row = self._conn.execute("SELECT COUNT(*) FROM artifacts").fetchone()
                disk_count = int(row[0]) if row else 0
            return {
                "memory_entries": len(self._cache),
                "memory_bytes": self._cache_bytes,
                "max_memory_bytes": self.config.max_memory_bytes,
                "max_entries": self.config.max_entries,
                "disk_entries": disk_count,
                "evictions": self._evictions,
                "stale_invalidations": self._stale_invalidations,
                "durable_wal": self._conn is not None,
            }

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            if self._conn is not None:
                try:
                    self._conn.execute("PRAGMA wal_checkpoint(PASSIVE);")
                except sqlite3.Error:
                    pass
                self._conn.close()
                self._conn = None

    # ---- internal helpers (caller holds self._lock) ----

    def _row_to_record(self, row: Tuple[Any, ...]) -> ArtifactRecord:
        return ArtifactRecord(
            artifact_id=row[0],
            session_id=row[1],
            resource_uri=row[2],
            version=int(row[3]),
            content_hash=row[4],
            content_kind=row[5],
            char_len=int(row[6]),
            line_count=int(row[7]),
            created_at=float(row[8]),
            expires_at=float(row[9]),
            is_stale=bool(row[10]),
            metadata=json.loads(row[11]) if row[11] else {},
        )

    def _exists_locked(self, artifact_id: str) -> bool:
        if artifact_id in self._cache:
            return True
        if self._conn is not None:
            row = self._conn.execute(
                "SELECT 1 FROM artifacts WHERE artifact_id = ?", (artifact_id,)
            ).fetchone()
            return row is not None
        return False

    def _get_latest_record_locked(
        self, session_id: str, resource_uri: str
    ) -> Optional[ArtifactRecord]:
        if self._conn is not None:
            row = self._conn.execute(
                """
                SELECT artifact_id, session_id, resource_uri, version,
                       content_hash, content_kind, char_len, line_count,
                       created_at, expires_at, is_stale, metadata_json
                FROM artifacts
                WHERE session_id = ? AND resource_uri = ?
                ORDER BY version DESC
                LIMIT 1
                """,
                (session_id, resource_uri),
            ).fetchone()
            return self._row_to_record(row) if row is not None else None

        aids = self._uri_versions.get((session_id, resource_uri))
        if not aids:
            return None
        for aid in reversed(aids):
            entry = self._cache.get(aid)
            if entry is not None:
                return entry[0]
        return None

    def _mark_uri_stale_locked(
        self, session_id: str, resource_uri: str, exclude_id: Optional[str]
    ) -> int:
        updated = 0
        for aid in list(self._uri_versions.get((session_id, resource_uri), [])):
            if aid == exclude_id:
                continue
            entry = self._cache.get(aid)
            if entry is None:
                continue
            rec, payload, size_b = entry
            if not rec.is_stale:
                stale_rec = ArtifactRecord(
                    artifact_id=rec.artifact_id,
                    session_id=rec.session_id,
                    resource_uri=rec.resource_uri,
                    version=rec.version,
                    content_hash=rec.content_hash,
                    content_kind=rec.content_kind,
                    char_len=rec.char_len,
                    line_count=rec.line_count,
                    created_at=rec.created_at,
                    expires_at=rec.expires_at,
                    is_stale=True,
                    metadata=rec.metadata,
                )
                self._cache[aid] = (stale_rec, payload, size_b)
                updated += 1
        return updated

    def _cache_touch_locked(self, artifact_id: str) -> None:
        if artifact_id in self._cache:
            self._cache.move_to_end(artifact_id)

    def _cache_delete_locked(self, artifact_id: str) -> None:
        removed = self._cache.pop(artifact_id, None)
        if removed is not None:
            rec, _, size_b = removed
            self._cache_bytes = max(0, self._cache_bytes - size_b)
            if rec.resource_uri:
                key = (rec.session_id, rec.resource_uri)
                lst = self._uri_versions.get(key)
                if lst is not None:
                    try:
                        lst.remove(artifact_id)
                    except ValueError:
                        pass
                    if not lst:
                        del self._uri_versions[key]

    def _cache_put_locked(self, record: ArtifactRecord, payload: str) -> None:
        size_b = len(payload.encode("utf-8", errors="replace")) + 256
        if record.artifact_id in self._cache:
            self._cache_delete_locked(record.artifact_id)

        # If a single payload exceeds memory cap when SQLite WAL exists, skip RAM cache
        if size_b > self.config.max_memory_bytes and self._conn is not None:
            return

        while self._cache and (
            len(self._cache) >= self.config.max_entries
            or self._cache_bytes + size_b > self.config.max_memory_bytes
        ):
            evicted_id, _ = next(iter(self._cache.items()))
            self._cache_delete_locked(evicted_id)
            self._evictions += 1

        self._cache[record.artifact_id] = (record, payload, size_b)
        self._cache_bytes += size_b
        if record.resource_uri:
            key = (record.session_id, record.resource_uri)
            lst = self._uri_versions.setdefault(key, [])
            if record.artifact_id not in lst:
                lst.append(record.artifact_id)
