"""Multi-Pod shared live state verification for RedisPrefixIndex & RedisArtifactStore.

Uses a thread-safe in-memory Redis server implementing the exact subset of
redis-py commands used by both adapters so multiple independent
``ContextPilotEngine`` instances (simulating separate K8s Pods with zero shared
Python memory) can be tested deterministically without requiring a live Redis
daemon during unit tests.
"""

from __future__ import annotations

import io
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

import pytest

from contextpilot.v1 import (
    ArtifactStoreConfig,
    ContextPilotEngine,
    CP1Config,
    HealthStatus,
    IndexConfig,
    LocalFSBlobStore,
    RedisArtifactStore,
    RedisPrefixIndex,
    S3BlobStore,
    SessionMemoryConfig,
)


class _InMemoryRedisBackend:
    """Thread-safe minimal Redis server backing multiple independent Pod clients."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._strings: Dict[str, str] = {}
        self._sets: Dict[str, Set[str]] = {}
        self._zsets: Dict[str, Dict[str, float]] = {}
        self._hashes: Dict[str, Dict[str, str]] = {}
        self._expires: Dict[str, float] = {}
        self.fail_with: Optional[Exception] = None

    def _check_fault(self) -> None:
        if self.fail_with is not None:
            raise self.fail_with

    def _purge_if_expired_locked(self, key: str) -> None:
        exp = self._expires.get(key)
        if exp is not None and exp <= time.time():
            self._delete_locked(key)

    def _delete_locked(self, key: str) -> int:
        existed = any(
            key in store
            for store in (self._strings, self._sets, self._zsets, self._hashes)
        )
        self._strings.pop(key, None)
        self._sets.pop(key, None)
        self._zsets.pop(key, None)
        self._hashes.pop(key, None)
        self._expires.pop(key, None)
        return 1 if existed else 0

    def set(self, key: str, value: str, ex: Optional[int] = None) -> bool:
        with self._lock:
            self._check_fault()
            self._strings[key] = str(value)
            if ex is not None:
                self._expires[key] = time.time() + float(ex)
            return True

    def get(self, key: str) -> Optional[str]:
        with self._lock:
            self._check_fault()
            self._purge_if_expired_locked(key)
            return self._strings.get(key)

    def mget(self, keys: Sequence[str]) -> List[Optional[str]]:
        with self._lock:
            self._check_fault()
            out: List[Optional[str]] = []
            for k in keys:
                self._purge_if_expired_locked(k)
                out.append(self._strings.get(k))
            return out

    def incr(self, key: str) -> int:
        with self._lock:
            self._check_fault()
            self._purge_if_expired_locked(key)
            val = int(self._strings.get(key, "0")) + 1
            self._strings[key] = str(val)
            return val

    def delete(self, *keys: str) -> int:
        with self._lock:
            self._check_fault()
            return sum(self._delete_locked(k) for k in keys)

    def expire(self, key: str, seconds: int) -> bool:
        with self._lock:
            self._check_fault()
            self._expires[key] = time.time() + float(seconds)
            return True

    def sadd(self, key: str, *members: str) -> int:
        with self._lock:
            self._check_fault()
            self._purge_if_expired_locked(key)
            s = self._sets.setdefault(key, set())
            before = len(s)
            for m in members:
                s.add(str(m))
            return len(s) - before

    def smembers(self, key: str) -> Set[str]:
        with self._lock:
            self._check_fault()
            self._purge_if_expired_locked(key)
            return set(self._sets.get(key, set()))

    def srem(self, key: str, *members: str) -> int:
        with self._lock:
            self._check_fault()
            s = self._sets.get(key)
            if not s:
                return 0
            removed = 0
            for m in members:
                if str(m) in s:
                    s.remove(str(m))
                    removed += 1
            if not s:
                self._sets.pop(key, None)
            return removed

    def zadd(self, key: str, mapping: Dict[str, float]) -> int:
        with self._lock:
            self._check_fault()
            self._purge_if_expired_locked(key)
            z = self._zsets.setdefault(key, {})
            added = 0
            for m, sc in mapping.items():
                ms = str(m)
                if ms not in z:
                    added += 1
                z[ms] = float(sc)
            return added

    def zcard(self, key: str) -> int:
        with self._lock:
            self._check_fault()
            self._purge_if_expired_locked(key)
            return len(self._zsets.get(key, {}))

    def zrange(self, key: str, start: int, end: int) -> List[str]:
        with self._lock:
            self._check_fault()
            self._purge_if_expired_locked(key)
            z = self._zsets.get(key, {})
            ordered = [m for m, _ in sorted(z.items(), key=lambda kv: (kv[1], kv[0]))]
            n = len(ordered)
            if n == 0:
                return []
            if start < 0:
                start = max(0, n + start)
            if end < 0:
                end = n + end
            return ordered[start : end + 1]

    def zrangebyscore(self, key: str, min_s: Any, max_s: Any) -> List[str]:
        with self._lock:
            self._check_fault()
            self._purge_if_expired_locked(key)
            lo = float("-inf") if min_s == "-inf" else float(min_s)
            hi = float("inf") if max_s == "+inf" else float(max_s)
            z = self._zsets.get(key, {})
            items = [(m, sc) for m, sc in z.items() if lo <= sc <= hi]
            items.sort(key=lambda kv: (kv[1], kv[0]))
            return [m for m, _ in items]

    def zrem(self, key: str, *members: str) -> int:
        with self._lock:
            self._check_fault()
            z = self._zsets.get(key)
            if not z:
                return 0
            removed = 0
            for m in members:
                if str(m) in z:
                    del z[str(m)]
                    removed += 1
            return removed

    def hset(self, key: str, mapping: Dict[str, str]) -> int:
        with self._lock:
            self._check_fault()
            self._purge_if_expired_locked(key)
            h = self._hashes.setdefault(key, {})
            for k, v in mapping.items():
                h[str(k)] = str(v)
            return len(mapping)

    def hgetall(self, key: str) -> Dict[str, str]:
        with self._lock:
            self._check_fault()
            self._purge_if_expired_locked(key)
            return dict(self._hashes.get(key, {}))

    def pipeline(self, transaction: bool = False) -> "_InMemoryPipeline":
        return _InMemoryPipeline(self)


class _InMemoryPipeline:
    def __init__(self, backend: _InMemoryRedisBackend) -> None:
        self._backend = backend
        self._ops: List[Tuple[str, tuple, dict]] = []

    def __getattr__(self, name: str):
        def _record(*args, **kwargs):
            self._ops.append((name, args, kwargs))
            return self
        return _record

    def execute(self) -> List[Any]:
        out: List[Any] = []
        for name, args, kwargs in self._ops:
            out.append(getattr(self._backend, name)(*args, **kwargs))
        self._ops.clear()
        return out


# ---------------------------------------------------------------------------
# 1. Cross-Pod Live Prefix Sharing (Pod A warms -> Pod B immediately hits)
# ---------------------------------------------------------------------------


def test_cross_pod_live_prefix_sharing_and_eviction_sync():
    shared_redis = _InMemoryRedisBackend()
    cfg = CP1Config(index=IndexConfig(max_entries=100, ttl_seconds=600.0))

    # Two completely separate engine instances (simulating two K8s Pods)
    pod_a = ContextPilotEngine.with_redis(shared_redis, cfg, key_prefix="prod", node_id="pod-a")
    pod_b = ContextPilotEngine.with_redis(shared_redis, cfg, key_prefix="prod", node_id="pod-b")
    try:
        # Pod A handles Request 1 -> seeds prefix [doc1, doc2, doc3] in shared Redis
        r1 = pod_a.optimize_online(["doc1", "doc2", "doc3"], "Q1?", model="gpt-6.3-astra")
        assert r1.order_result is not None
        assert r1.order_result.matched_prefix_len == 0
        seed_eid = r1.order_result.entry_id

        # Pod B handles Request 2 (shuffled order) -> hits Pod A's prefix immediately!
        r2 = pod_b.optimize_online(["doc3", "doc2", "doc1", "doc4"], "Q2?", model="gpt-6.3-astra")
        assert r2.order_result is not None
        assert r2.order_result.matched_entry_id == seed_eid
        assert r2.order_result.matched_prefix_len == 3
        dev_docs = [m["content"] for m in r2.compiled.payload["input"][:-1]]
        assert dev_docs[:3] == ["doc1", "doc2", "doc3"]

        # External KV-cache eviction callback (e.g. SGLang) clears entry across ALL Pods
        removed = pod_a.index.evict_entries([seed_eid, r2.order_result.entry_id])
        assert removed == 2
        assert pod_b.index.stats()["entries"] == 0
    finally:
        pod_a.close()
        pod_b.close()


# ---------------------------------------------------------------------------
# 2. Cross-Pod Bounded LRU + TTL Eviction + Batch Warming
# ---------------------------------------------------------------------------


def test_redis_index_bounds_ttl_and_batch_warm():
    shared_redis = _InMemoryRedisBackend()
    idx_a = RedisPrefixIndex(
        shared_redis,
        IndexConfig(max_entries=5, ttl_seconds=10.0),
        key_prefix="test:idx",
        node_id="pod-a",
        cleanup_interval=1,
    )
    idx_b = RedisPrefixIndex(
        shared_redis,
        IndexConfig(max_entries=5, ttl_seconds=10.0),
        key_prefix="test:idx",
        node_id="pod-b",
        cleanup_interval=1,
    )

    t0 = 1000.0
    for i in range(12):
        idx_a.search_and_insert([100 + i, 200 + i], now=t0 + i * 0.1)

    # Strictly bounded at max_entries=5 across Pods
    assert idx_b.stats()["entries"] <= 5
    assert idx_a.stats()["evictions"] >= 7

    # Advance past TTL -> expired entries are swept cleanly
    idx_b.search_and_insert([9999, 8888], now=t0 + 50.0)
    assert idx_b.stats()["entries"] == 1

    # Batch warming on Pod A makes subtrees immediately hot on Pod B
    batch = [[1, 2, 3], [2, 1, 4], [1, 2, 5]]
    sched = idx_a.reorder_and_schedule_batch(batch, record_in_live_index=True, now=t0 + 51.0)
    assert sched.estimated_prefix_overlap > 0.4
    online_b = idx_b.search_and_insert([99, 2, 1], now=t0 + 51.5)
    assert online_b.matched_prefix_len == 2


# ---------------------------------------------------------------------------
# 3. Cross-Pod Versioned Artifact Sharing & Atomic Stale Invalidation
# ---------------------------------------------------------------------------


def test_cross_pod_artifact_spill_slice_and_stale_invalidation():
    shared_redis = _InMemoryRedisBackend()
    cfg = CP1Config(
        artifact_store=ArtifactStoreConfig(max_entries=50, ttl_seconds=3600.0),
        session_memory=SessionMemoryConfig(spill_threshold_chars=300, preview_chars=60),
    )

    pod_a = ContextPilotEngine.with_redis(shared_redis, cfg, key_prefix="shared", node_id="pod-a")
    pod_b = ContextPilotEngine.with_redis(shared_redis, cfg, key_prefix="shared", node_id="pod-b")
    pod_c = ContextPilotEngine.with_redis(shared_redis, cfg, key_prefix="shared", node_id="pod-c")
    try:
        # Pod A spills a large tool result
        big_report = "\n".join(f"line {i}: Q4 revenue audit item {i}" for i in range(1, 61))
        entry = pod_a.ingest_tool_result(
            "sess-99", tool_name="read_file", content=big_report, resource_uri="q4_audit.txt"
        )
        assert entry.spilled is True and entry.artifact_id is not None

        # Pod B (different process!) slices lines 15..17 from shared Redis
        sl_b = pod_b.read_artifact_slice(entry.artifact_id, start_line=15, end_line=17)
        assert sl_b is not None
        assert sl_b.is_stale is False
        assert "line 15: Q4 revenue audit item 15" in sl_b.content

        # Pod C edits/invalidates q4_audit.txt -> Pod A & Pod B immediately see STALE
        n_inv = pod_c.invalidate_resource("sess-99", "q4_audit.txt")
        assert n_inv == 1

        sl_after = pod_a.read_artifact_slice(entry.artifact_id, start_line=1, end_line=2)
        assert sl_after is not None
        assert sl_after.is_stale is True
        assert "STALE" in sl_after.warning

        # Cross-Pod JSON path reading
        j_rec = pod_a.artifact_store.put(
            session_id="sess-99",
            content=json.dumps({"deal": {"cap_usd": 2500000}}),
            resource_uri="terms.json",
            content_kind="json",
        )
        _, cap = pod_b.read_artifact_json_path(j_rec.artifact_id, "deal.cap_usd")
        assert cap == 2500000

        # Compaction removes stale items cleanly
        comp = pod_b.compact(purge_stale=True)
        assert comp["removed_disk"] >= 1
    finally:
        pod_a.close()
        pod_b.close()
        pod_c.close()


# ---------------------------------------------------------------------------
# 4. 8-Pod Concurrent Stress Test + Redis Outage Fail-Open Verification
# ---------------------------------------------------------------------------


def test_multipod_concurrency_and_redis_outage_fail_open():
    shared_redis = _InMemoryRedisBackend()
    cfg = CP1Config(
        index=IndexConfig(max_entries=120, ttl_seconds=600.0),
        artifact_store=ArtifactStoreConfig(max_entries=120, ttl_seconds=600.0),
        session_memory=SessionMemoryConfig(spill_threshold_chars=256),
        fail_open=True,
    )
    pods = [
        ContextPilotEngine.with_redis(shared_redis, cfg, key_prefix="cluster", node_id=f"pod-{i}")
        for i in range(8)
    ]
    errors: List[Exception] = []

    def _run_pod(pid: int) -> None:
        eng = pods[pid]
        try:
            for step in range(25):
                docs = [f"shared_{step % 4}", f"shared_{(step + 1) % 4}", f"p{pid}_s{step}"]
                r = eng.optimize_online(docs, f"Q {pid}-{step}", model="gpt-6.3-astra")
                assert not r.used_fail_open
                body = f"pod={pid} step={step}\n" + ("audit row\n" * 40)
                e = eng.ingest_tool_result(
                    f"s-{pid % 3}", tool_name="read", content=body, resource_uri=f"f{step % 5}.txt"
                )
                if e.artifact_id:
                    assert eng.read_artifact_slice(e.artifact_id, 1, 3) is not None
        except Exception as exc:
            errors.append(exc)

    try:
        with ThreadPoolExecutor(max_workers=8) as ex:
            for f in [ex.submit(_run_pod, i) for i in range(8)]:
                f.result()

        assert not errors, f"Multi-Pod concurrency errors: {errors}"
        assert pods[0].index.stats()["entries"] <= 120
        assert pods[0].health().status == HealthStatus.HEALTHY

        # Simulate sudden Redis network outage -> fail_open=True keeps traffic flowing!
        shared_redis.fail_with = ConnectionError("redis connection refused")
        res = pods[0].optimize_online(["c1", "c2"], "still works?", model="gpt-6.3-astra")
        assert res.used_fail_open is True
        assert "redis connection refused" in res.fallback_reason
        assert res.compiled.payload["input"][0]["content"] == "c1"

        h = pods[0].health()
        assert h.status == HealthStatus.DEGRADED
        assert any("unreachable" in w for w in h.warnings)
    finally:
        shared_redis.fail_with = None
        for p in pods:
            p.close()


# ---------------------------------------------------------------------------
# 5. Tiered Control/Data Plane: Redis Metadata + Durable BlobStore (FS & S3)
# ---------------------------------------------------------------------------


def test_tiered_redis_metadata_with_local_fs_and_s3_blob_stores(tmp_path: Path):
    shared_redis = _InMemoryRedisBackend()
    fs_blobs = LocalFSBlobStore(tmp_path / "shared_blobs")
    cfg = CP1Config(
        artifact_store=ArtifactStoreConfig(
            max_entries=100,
            ttl_seconds=3600.0,
            inline_blob_threshold_bytes=512,
        ),
        session_memory=SessionMemoryConfig(spill_threshold_chars=300, preview_chars=60),
    )

    pod_a = ContextPilotEngine.with_redis(
        shared_redis, cfg, key_prefix="tiered", node_id="pod-a", blob_store=fs_blobs
    )
    pod_b = ContextPilotEngine.with_redis(
        shared_redis, cfg, key_prefix="tiered", node_id="pod-b", blob_store=fs_blobs
    )
    try:
        # Large artifact (> 512 bytes) -> metadata in Redis, heavy body offloaded to LocalFSBlobStore
        large_doc = "\n".join(f"row {i}: detailed contract schedule text" for i in range(1, 81))
        e_a = pod_a.ingest_tool_result(
            "s-1", tool_name="read_file", content=large_doc, resource_uri="schedule.txt"
        )
        assert e_a.spilled is True and e_a.artifact_id is not None

        # Verify Redis RAM holds ZERO heavy payload bytes — only tiny metadata + blob_uri
        raw_hash = shared_redis.hgetall(f"tiered:art:item:{e_a.artifact_id}")
        assert raw_hash["payload"] == ""
        assert raw_hash["blob_uri"].startswith("fileblob://")
        assert fs_blobs.exists(raw_hash["blob_uri"])

        # Content-addressed dedup: second session storing identical payload writes ZERO extra blob files
        e_dup = pod_b.ingest_tool_result(
            "s-2", tool_name="read_file", content=large_doc, resource_uri="copy_schedule.txt"
        )
        assert e_dup.artifact_id is not None
        blob_files = list((tmp_path / "shared_blobs").rglob("*.blob"))
        assert len(blob_files) == 1

        # Pod B reads lines 40..42 transparently from durable blob store
        sl = pod_b.read_artifact_slice(e_a.artifact_id, start_line=40, end_line=42)
        assert sl is not None and not sl.is_stale
        assert "row 40: detailed contract schedule text" in sl.content

        # Pod B invalidates resource -> Redis control plane marks STALE instantaneously for Pod A
        pod_b.invalidate_resource("s-1", "schedule.txt")
        sl_stale = pod_a.read_artifact_slice(e_a.artifact_id, start_line=1, end_line=2)
        assert sl_stale is not None and sl_stale.is_stale is True
        assert pod_a.artifact_store.stats()["tiered_blob_store"] is True
        assert pod_a.artifact_store.stats()["blobs_offloaded"] >= 1
    finally:
        pod_a.close()
        pod_b.close()

    # S3BlobStore adapter verification with a minimal boto3-compatible fake S3 client
    class _FakeS3Client:
        def __init__(self) -> None:
            self.objects: Dict[Tuple[str, str], bytes] = {}

        def put_object(self, *, Bucket: str, Key: str, Body: bytes) -> None:
            self.objects[(Bucket, Key)] = bytes(Body)

        def get_object(self, *, Bucket: str, Key: str) -> Dict[str, Any]:
            if (Bucket, Key) not in self.objects:
                raise KeyError("NoSuchKey")
            return {"Body": io.BytesIO(self.objects[(Bucket, Key)])}

        def head_object(self, *, Bucket: str, Key: str) -> Dict[str, Any]:
            if (Bucket, Key) not in self.objects:
                raise KeyError("404")
            return {"ContentLength": len(self.objects[(Bucket, Key)])}

        def delete_object(self, *, Bucket: str, Key: str) -> None:
            self.objects.pop((Bucket, Key), None)

    fake_s3 = _FakeS3Client()
    s3_store = S3BlobStore(fake_s3, bucket="legal-artifacts", prefix="prod/cp1")
    with ContextPilotEngine.with_redis(
        shared_redis, cfg, key_prefix="s3tiered", node_id="pod-s3", blob_store=s3_store
    ) as eng_s3:
        payload = "\n".join(f"clause {i}: indemnification obligation text" for i in range(1, 61))
        ent = eng_s3.ingest_tool_result(
            "s-s3", tool_name="read_pdf", content=payload, resource_uri="msa.pdf"
        )
        assert ent.artifact_id is not None
        assert len(fake_s3.objects) == 1
        raw_h = shared_redis.hgetall(f"s3tiered:art:item:{ent.artifact_id}")
        assert raw_h["payload"] == ""
        assert raw_h["blob_uri"].startswith("s3://legal-artifacts/prod/cp1/")
        sl_s3 = eng_s3.read_artifact_slice(ent.artifact_id, start_line=10, end_line=11)
        assert sl_s3 is not None and "clause 10:" in sl_s3.content
