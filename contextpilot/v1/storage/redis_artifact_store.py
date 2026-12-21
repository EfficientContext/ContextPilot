"""Shared Redis-backed versioned artifact store for multi-Pod deployments.

Implements :class:`ArtifactStorePort` so large tool outputs spilled by Pod A
can be deterministically sliced by Pod B and atomically invalidated across all
Pods when Pod C modifies a resource.
"""

from __future__ import annotations

import hashlib
import json
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

from ..core.config import ArtifactStoreConfig
from ..core.interfaces import BlobStorePort
from .artifact_store import ArtifactRecord, SliceResult


def _as_str(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _decode_hash(raw: Dict[Any, Any]) -> Dict[str, str]:
    return {_as_str(k): _as_str(v) for k, v in raw.items()}


class RedisArtifactStore:
    """Multi-Pod shared versioned artifact store backed by Redis."""

    def __init__(
        self,
        client: Any,
        config: Optional[ArtifactStoreConfig] = None,
        *,
        key_prefix: str = "cp1:art",
        blob_store: Optional[BlobStorePort] = None,
    ) -> None:
        self.client = client
        self.config = config or ArtifactStoreConfig()
        self.key_prefix = key_prefix.rstrip(":")
        self.blob_store = blob_store
        self._lock = threading.Lock()
        self._evictions = 0
        self._stale_invalidations = 0
        self._blobs_offloaded = 0
        self._closed = False

    @classmethod
    def from_url(
        cls,
        redis_url: str,
        config: Optional[ArtifactStoreConfig] = None,
        *,
        key_prefix: str = "cp1:art",
        socket_timeout: float = 0.5,
        socket_connect_timeout: float = 0.5,
        **redis_kwargs: Any,
    ) -> "RedisArtifactStore":
        try:
            import redis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "redis package is required for RedisArtifactStore.from_url; "
                "install with `pip install contextpilot[redis]`."
            ) from exc
        client = redis.Redis.from_url(
            redis_url,
            decode_responses=True,
            socket_timeout=socket_timeout,
            socket_connect_timeout=socket_connect_timeout,
            **redis_kwargs,
        )
        return cls(client, config=config, key_prefix=key_prefix)

    # ---- Key builders ----

    def _k_item(self, artifact_id: str) -> str:
        return f"{self.key_prefix}:item:{artifact_id}"

    def _k_uri(self, session_id: str, resource_uri: str) -> str:
        h = hashlib.blake2b(f"{session_id}|{resource_uri}".encode("utf-8"), digest_size=12).hexdigest()
        return f"{self.key_prefix}:uri:{h}"

    def _k_ver(self, session_id: str, resource_uri: str) -> str:
        h = hashlib.blake2b(f"{session_id}|{resource_uri}".encode("utf-8"), digest_size=12).hexdigest()
        return f"{self.key_prefix}:ver:{h}"

    def _k_lru(self) -> str:
        return f"{self.key_prefix}:lru"

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("RedisArtifactStore is closed")

    # ---- ArtifactStorePort implementation ----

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
        self._ensure_open()
        ts = time.time() if now is None else float(now)
        ttl = max(1, int(self.config.ttl_seconds))
        expires_at = ts + self.config.ttl_seconds
        content_hash = hashlib.blake2b(
            content.encode("utf-8", errors="replace"), digest_size=16
        ).hexdigest()
        meta = dict(metadata) if metadata else {}

        prior_ids: List[str] = []
        if resource_uri:
            uri_key = self._k_uri(session_id, resource_uri)
            prior_raw = self.client.zrange(uri_key, 0, -1)
            prior_ids = [_as_str(x) for x in prior_raw] if prior_raw else []
            if prior_ids:
                latest_loaded = self.get(prior_ids[-1], now=ts)
                if latest_loaded is not None:
                    latest_rec, _ = latest_loaded
                    if (
                        not latest_rec.is_stale
                        and latest_rec.content_hash == content_hash
                        and latest_rec.expires_at > ts
                    ):
                        self.client.zadd(self._k_lru(), {latest_rec.artifact_id: ts})
                        return latest_rec
            next_version = int(self.client.incr(self._k_ver(session_id, resource_uri)))
        else:
            next_version = 1

        salt = hashlib.blake2b(
            f"{session_id}|{resource_uri}|{next_version}".encode("utf-8"), digest_size=4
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

        # Data-plane offloading: keep Redis RAM strictly for tiny metadata when BlobStorePort is attached
        payload_bytes = content.encode("utf-8", errors="replace")
        blob_uri = ""
        inline_payload = content
        if (
            self.blob_store is not None
            and len(payload_bytes) > self.config.inline_blob_threshold_bytes
        ):
            blob_uri = self.blob_store.put_blob(content_hash, payload_bytes)
            inline_payload = ""
            with self._lock:
                self._blobs_offloaded += 1

        pipe = self.client.pipeline(transaction=False)
        # Mark all prior versions of this resource stale across all Pods
        for old_id in prior_ids:
            pipe.hset(self._k_item(old_id), mapping={"is_stale": "1"})

        item_key = self._k_item(art_id)
        pipe.hset(
            item_key,
            mapping={
                "artifact_id": record.artifact_id,
                "session_id": record.session_id,
                "resource_uri": record.resource_uri,
                "version": str(record.version),
                "content_hash": record.content_hash,
                "content_kind": record.content_kind,
                "char_len": str(record.char_len),
                "line_count": str(record.line_count),
                "created_at": str(record.created_at),
                "expires_at": str(record.expires_at),
                "is_stale": "0",
                "metadata_json": json.dumps(record.metadata, sort_keys=True, ensure_ascii=False),
                "blob_uri": blob_uri,
                "payload": inline_payload,
            },
        )
        pipe.expire(item_key, ttl)
        if resource_uri:
            uri_key = self._k_uri(session_id, resource_uri)
            pipe.zadd(uri_key, {art_id: float(next_version)})
            pipe.expire(uri_key, ttl)
            pipe.expire(self._k_ver(session_id, resource_uri), ttl)
        pipe.zadd(self._k_lru(), {art_id: ts})
        pipe.zcard(self._k_lru())
        results = pipe.execute()

        total = int(results[-1] or 0)
        if total > self.config.max_entries:
            self._evict_overflow(total - self.config.max_entries)
        return record

    def invalidate_resource(self, session_id: str, resource_uri: str) -> int:
        self._ensure_open()
        if not resource_uri:
            return 0
        uri_key = self._k_uri(session_id, resource_uri)
        raw_ids = self.client.zrange(uri_key, 0, -1)
        if not raw_ids:
            return 0
        aids = [_as_str(x) for x in raw_ids]
        pipe = self.client.pipeline(transaction=False)
        for aid in aids:
            pipe.hset(self._k_item(aid), mapping={"is_stale": "1"})
        pipe.execute()
        with self._lock:
            self._stale_invalidations += len(aids)
        return len(aids)

    def get(
        self, artifact_id: str, *, now: Optional[float] = None
    ) -> Optional[Tuple[ArtifactRecord, str]]:
        self._ensure_open()
        ts = time.time() if now is None else float(now)
        raw = self.client.hgetall(self._k_item(artifact_id))
        if not raw:
            return None
        d = _decode_hash(raw)
        if "artifact_id" not in d:
            return None
        expires_at = float(d["expires_at"])
        if expires_at <= ts:
            self.client.delete(self._k_item(artifact_id))
            self.client.zrem(self._k_lru(), artifact_id)
            return None

        rec = ArtifactRecord(
            artifact_id=d["artifact_id"],
            session_id=d["session_id"],
            resource_uri=d["resource_uri"],
            version=int(d["version"]),
            content_hash=d["content_hash"],
            content_kind=d["content_kind"],
            char_len=int(d["char_len"]),
            line_count=int(d["line_count"]),
            created_at=float(d["created_at"]),
            expires_at=expires_at,
            is_stale=(d.get("is_stale") == "1"),
            metadata=json.loads(d["metadata_json"]) if d.get("metadata_json") else {},
        )
        blob_uri = d.get("blob_uri", "")
        if blob_uri:
            if self.blob_store is None:
                return None
            raw_blob = self.blob_store.get_blob(blob_uri)
            if raw_blob is None:
                return None
            payload = raw_blob.decode("utf-8", errors="replace")
        else:
            payload = d.get("payload", "")

        self.client.zadd(self._k_lru(), {artifact_id: ts})
        return rec, payload

    def read_slice(
        self,
        artifact_id: str,
        start_line: int = 1,
        end_line: int = 100,
        *,
        now: Optional[float] = None,
    ) -> Optional[SliceResult]:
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
            content="\n".join(lines[s_idx:e_idx]),
            warning=warn,
        )

    def read_json_path(
        self,
        artifact_id: str,
        path: str,
        *,
        now: Optional[float] = None,
    ) -> Optional[Tuple[ArtifactRecord, Any]]:
        loaded = self.get(artifact_id, now=now)
        if loaded is None:
            return None
        rec, payload = loaded
        cur: Any = json.loads(payload)
        if path.strip():
            for seg in path.split("."):
                cur = cur[int(seg)] if isinstance(cur, list) else cur[seg]
        return rec, cur

    def compact(
        self, *, now: Optional[float] = None, purge_stale: bool = False
    ) -> Dict[str, int]:
        self._ensure_open()
        ts = time.time() if now is None else float(now)
        all_ids_raw = self.client.zrange(self._k_lru(), 0, -1)
        removed = 0
        for raw_id in all_ids_raw or []:
            aid = _as_str(raw_id)
            raw = self.client.hgetall(self._k_item(aid))
            if not raw:
                self.client.zrem(self._k_lru(), aid)
                removed += 1
                continue
            d = _decode_hash(raw)
            expired = float(d.get("expires_at", "0")) <= ts
            stale = d.get("is_stale") == "1"
            if expired or (purge_stale and stale):
                self.client.delete(self._k_item(aid))
                self.client.zrem(self._k_lru(), aid)
                removed += 1
        return {"removed_memory": 0, "removed_disk": removed}

    def stats(self) -> Dict[str, Any]:
        entries = 0
        reachable = True
        try:
            entries = int(self.client.zcard(self._k_lru()) or 0)
        except Exception:
            reachable = False
        with self._lock:
            return {
                "backend": "redis",
                "reachable": reachable,
                "key_prefix": self.key_prefix,
                "memory_entries": entries,
                "memory_bytes": 0,
                "max_memory_bytes": self.config.max_memory_bytes,
                "max_entries": self.config.max_entries,
                "disk_entries": entries,
                "evictions": self._evictions,
                "stale_invalidations": self._stale_invalidations,
                "tiered_blob_store": self.blob_store is not None,
                "blobs_offloaded": self._blobs_offloaded,
                "durable_wal": False,
            }

    def close(self) -> None:
        self._closed = True

    def _evict_overflow(self, count: int) -> None:
        if count <= 0:
            return
        oldest = self.client.zrange(self._k_lru(), 0, count - 1)
        if not oldest:
            return
        pipe = self.client.pipeline(transaction=False)
        for raw_id in oldest:
            aid = _as_str(raw_id)
            pipe.delete(self._k_item(aid))
            pipe.zrem(self._k_lru(), aid)
        pipe.execute()
        with self._lock:
            self._evictions += len(oldest)
