"""Shared Redis-backed bounded fingerprint prefix index for multi-Pod deployments.

Implements :class:`PrefixIndexPort` using only standard Redis primitives
(``STRING``, ``SET``, ``ZSET``, ``MGET``, ``pipeline``) with zero mandatory
runtime dependency on ``redis-py``:
  - Pass any ``redis.Redis``-compatible client directly via DI, or use
    :meth:`RedisPrefixIndex.from_url`.
  - Stores ONLY 64-bit integer fingerprints (zero raw document text).
  - Keeps online search to 2–3 pipelined round-trips (zero N+1 queries).
  - Supports external engine eviction synchronization via :meth:`evict_entries`
    (e.g., SGLang / vLLM KV-cache eviction callbacks).
"""

from __future__ import annotations

import hashlib
import os
import threading
import time
import uuid
from collections import Counter
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

from ..core.config import IndexConfig
from .fingerprint_index import (
    BatchScheduleResult,
    BoundedFingerprintIndex,
    OnlineOrderResult,
)


def _as_str(val: Any) -> str:
    if isinstance(val, bytes):
        return val.decode("utf-8", errors="replace")
    return str(val)


def _encode_fps(fps: Sequence[int]) -> str:
    return ",".join(str(int(x)) for x in fps)


def _decode_fps(raw: Any) -> Tuple[int, ...]:
    s = _as_str(raw).strip()
    if not s:
        return ()
    return tuple(int(tok) for tok in s.split(","))


class RedisPrefixIndex:
    """Multi-Pod live prefix index backed by Redis (implements ``PrefixIndexPort``).

    Redis key layout (prefixed by ``key_prefix``):
      - ``{p}:lru``        (ZSET): member=entry_id, score=last_access_ts
      - ``{p}:exp``        (ZSET): member=entry_id, score=expires_at
      - ``{p}:e:{eid}``    (STRING, EX=ttl): comma-joined 64-bit fingerprints
      - ``{p}:r:{root_fp}``(SET, EX=ttl): entry_ids anchored at ``root_fp``
      - ``{p}:p:{fp}``     (SET, EX=ttl): inverted postings (when root-lock off)
    """

    def __init__(
        self,
        client: Any,
        config: Optional[IndexConfig] = None,
        *,
        key_prefix: str = "cp1:idx",
        node_id: Optional[str] = None,
        cleanup_interval: int = 32,
    ) -> None:
        self.client = client
        self.config = config or IndexConfig()
        self.key_prefix = key_prefix.rstrip(":")
        self._cleanup_interval = max(1, int(cleanup_interval))

        # 16-bit node discriminator for lock-free globally unique 60-bit integer entry IDs
        raw_node = node_id or f"{os.getpid()}-{uuid.uuid4().hex[:8]}"
        self._node_bits = int.from_bytes(
            hashlib.blake2b(raw_node.encode("utf-8"), digest_size=2).digest(), "big"
        )
        self._lock = threading.Lock()
        self._local_seq = 0
        self._writes_since_cleanup = 0

        self._searches = 0
        self._prefix_hits = 0
        self._evictions = 0
        self._ttl_expirations = 0

    @classmethod
    def from_url(
        cls,
        redis_url: str,
        config: Optional[IndexConfig] = None,
        *,
        key_prefix: str = "cp1:idx",
        socket_timeout: float = 0.25,
        socket_connect_timeout: float = 0.25,
        **redis_kwargs: Any,
    ) -> "RedisPrefixIndex":
        """Construct from a Redis URL with tight production socket timeouts."""
        try:
            import redis  # type: ignore[import-not-found]
        except ImportError as exc:
            raise ImportError(
                "redis package is required for RedisPrefixIndex.from_url; "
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

    @staticmethod
    def fingerprint_str(text: str) -> int:
        return BoundedFingerprintIndex.fingerprint_str(text)

    # ---- Key builders ----

    def _k_lru(self) -> str:
        return f"{self.key_prefix}:lru"

    def _k_exp(self) -> str:
        return f"{self.key_prefix}:exp"

    def _k_entry(self, eid: int) -> str:
        return f"{self.key_prefix}:e:{eid}"

    def _k_root(self, fp: int) -> str:
        return f"{self.key_prefix}:r:{fp}"

    def _k_posting(self, fp: int) -> str:
        return f"{self.key_prefix}:p:{fp}"

    def _next_entry_id(self) -> int:
        with self._lock:
            self._local_seq = (self._local_seq + 1) & 0xFFFFFFFFFFF
            return (self._node_bits << 44) | self._local_seq

    # ---- Core PrefixIndexPort operations ----

    def search_and_insert(
        self,
        fingerprints: Sequence[int],
        *,
        group_ids: Optional[Sequence[Any]] = None,
        token_lens: Optional[Sequence[int]] = None,
        now: Optional[float] = None,
    ) -> OnlineOrderResult:
        ts = time.time() if now is None else float(now)
        with self._lock:
            self._searches += 1

        n = len(fingerprints)
        if n == 0:
            new_eid = self._write_entry((), ts, matched_eid=None)
            return OnlineOrderResult(
                entry_id=new_eid,
                reordered_indices=[],
                matched_entry_id=None,
                matched_prefix_len=0,
                root_fingerprint=None,
                was_reordered=False,
            )

        fp_list = [int(x) for x in fingerprints]
        fp_set = set(fp_list)
        tok_map = (
            {fp_list[i]: int(token_lens[i]) for i in range(n)}
            if token_lens is not None and len(token_lens) == n
            else {}
        )

        # RTT 1: Fetch prefix-root candidate entry IDs in one pipeline
        candidate_eids = self._fetch_candidate_ids(
            [self._k_root(fp) for fp in fp_set], limit=self.config.max_candidates
        )
        matched_via_root = True
        if not candidate_eids and not self.config.lock_prefix_roots:
            matched_via_root = False
            candidate_eids = self._fetch_candidate_ids(
                [self._k_posting(fp) for fp in fp_set], limit=self.config.max_candidates
            )

        # RTT 2: Bulk MGET candidate fingerprint tuples in one call
        candidates: Dict[int, Tuple[int, ...]] = {}
        stale_eids: List[int] = []
        if candidate_eids:
            raw_vals = self.client.mget([self._k_entry(eid) for eid in candidate_eids])
            for eid, raw in zip(candidate_eids, raw_vals):
                if raw is None:
                    stale_eids.append(eid)
                else:
                    candidates[eid] = _decode_fps(raw)

        # Local CPU scoring: prefix-first selection
        best_eid: Optional[int] = None
        best_score: Tuple[int, int, int] = (0, 0, 0)
        for eid, cand_fps in candidates.items():
            if not cand_fps:
                continue
            if matched_via_root:
                lcp_items = 0
                lcp_tokens = 0
                for fp in cand_fps:
                    if fp in fp_set:
                        lcp_items += 1
                        lcp_tokens += tok_map.get(fp, 1)
                    else:
                        break
                if lcp_items > 0:
                    total_ov = sum(1 for fp in cand_fps if fp in fp_set)
                    score = (lcp_tokens, lcp_items, total_ov)
                    if score > best_score:
                        best_score = score
                        best_eid = eid
            else:
                ov = sum(1 for fp in cand_fps if fp in fp_set)
                score = (0, 0, ov)
                if score > best_score:
                    best_score = score
                    best_eid = eid

        if best_eid is not None:
            with self._lock:
                self._prefix_hits += 1
            reordered_idx = BoundedFingerprintIndex._align_to_template(
                fp_list, candidates[best_eid], group_ids=group_ids
            )
        else:
            reordered_idx = list(range(n))

        reordered_fps = tuple(fp_list[i] for i in reordered_idx)
        matched_prefix_len = 0
        if best_eid is not None:
            for a, b in zip(reordered_fps, candidates[best_eid]):
                if a == b:
                    matched_prefix_len += 1
                else:
                    break

        # RTT 3: Single pipelined write + amortized bounded eviction
        new_eid = self._write_entry(
            reordered_fps, ts, matched_eid=best_eid, stale_eids=stale_eids
        )
        return OnlineOrderResult(
            entry_id=new_eid,
            reordered_indices=reordered_idx,
            matched_entry_id=best_eid,
            matched_prefix_len=matched_prefix_len,
            root_fingerprint=reordered_fps[0] if reordered_fps else None,
            was_reordered=(reordered_idx != list(range(n))),
        )

    def reorder_and_schedule_batch(
        self,
        batch_fingerprints: Sequence[Sequence[int]],
        *,
        batch_group_ids: Optional[Sequence[Optional[Sequence[Any]]]] = None,
        batch_token_lens: Optional[Sequence[Optional[Sequence[int]]]] = None,
        record_in_live_index: bool = False,
        now: Optional[float] = None,
    ) -> BatchScheduleResult:
        """Run O(N*K log K) local batch DFS scheduling and optionally warm Redis."""
        local = BoundedFingerprintIndex(self.config)
        res = local.reorder_and_schedule_batch(
            batch_fingerprints,
            batch_group_ids=batch_group_ids,
            batch_token_lens=batch_token_lens,
            record_in_live_index=False,
        )
        if record_in_live_index and res.scheduled_order:
            ts = time.time() if now is None else float(now)
            ttl = max(1, int(self.config.ttl_seconds))
            exp_ts = ts + self.config.ttl_seconds
            pipe = self.client.pipeline(transaction=False)
            for ci in res.scheduled_order:
                seq = tuple(
                    int(batch_fingerprints[ci][p])
                    for p in res.reordered_indices_per_context[ci]
                )
                eid = self._next_entry_id()
                self._queue_entry_write(pipe, eid, seq, ts, exp_ts, ttl)
            pipe.execute()
            self._enforce_bounds(ts)
        return res

    def evict_entries(self, entry_ids: Iterable[int]) -> int:
        """Synchronize external KV-cache evictions (e.g. SGLang / vLLM) across all Pods."""
        eids = [int(eid) for eid in entry_ids]
        if not eids:
            return 0
        raw_vals = self.client.mget([self._k_entry(eid) for eid in eids])
        pipe = self.client.pipeline(transaction=False)
        removed = 0
        for eid, raw in zip(eids, raw_vals):
            pipe.zrem(self._k_lru(), str(eid))
            pipe.zrem(self._k_exp(), str(eid))
            pipe.delete(self._k_entry(eid))
            if raw is not None:
                removed += 1
                fps = _decode_fps(raw)
                if fps:
                    pipe.srem(self._k_root(fps[0]), str(eid))
                    if not self.config.lock_prefix_roots:
                        for fp in set(fps):
                            pipe.srem(self._k_posting(fp), str(eid))
        pipe.execute()
        with self._lock:
            self._evictions += removed
        return removed

    def stats(self) -> Dict[str, Any]:
        entries = 0
        reachable = True
        try:
            entries = int(self.client.zcard(self._k_lru()) or 0)
        except Exception:
            reachable = False
        est_bytes = entries * BoundedFingerprintIndex._estimate_entry_bytes(16)
        with self._lock:
            return {
                "backend": "redis",
                "reachable": reachable,
                "key_prefix": self.key_prefix,
                "entries": entries,
                "max_entries": self.config.max_entries,
                "memory_bytes": est_bytes,
                "max_memory_bytes": self.config.max_memory_bytes,
                "searches": self._searches,
                "prefix_hits": self._prefix_hits,
                "evictions": self._evictions,
                "ttl_expirations": self._ttl_expirations,
            }

    # ---- Internal Redis pipeline helpers ----

    def _fetch_candidate_ids(self, keys: List[str], *, limit: int) -> List[int]:
        if not keys:
            return []
        pipe = self.client.pipeline(transaction=False)
        for k in keys:
            pipe.smembers(k)
        sets = pipe.execute()
        counts: Counter = Counter()
        for members in sets:
            if not members:
                continue
            for idx, m in enumerate(members):
                if idx >= self.config.max_postings_per_fp:
                    break
                try:
                    counts[int(_as_str(m))] += 1
                except ValueError:
                    continue
        return [eid for eid, _ in counts.most_common(limit)]

    def _queue_entry_write(
        self,
        pipe: Any,
        eid: int,
        fps: Tuple[int, ...],
        ts: float,
        exp_ts: float,
        ttl: int,
    ) -> None:
        eid_s = str(eid)
        pipe.set(self._k_entry(eid), _encode_fps(fps), ex=ttl)
        pipe.zadd(self._k_lru(), {eid_s: ts})
        pipe.zadd(self._k_exp(), {eid_s: exp_ts})
        if fps:
            rk = self._k_root(fps[0])
            pipe.sadd(rk, eid_s)
            pipe.expire(rk, ttl)
            if not self.config.lock_prefix_roots:
                for fp in set(fps):
                    pk = self._k_posting(fp)
                    pipe.sadd(pk, eid_s)
                    pipe.expire(pk, ttl)

    def _write_entry(
        self,
        fps: Tuple[int, ...],
        ts: float,
        *,
        matched_eid: Optional[int],
        stale_eids: Sequence[int] = (),
    ) -> int:
        eid = self._next_entry_id()
        ttl = max(1, int(self.config.ttl_seconds))
        exp_ts = ts + self.config.ttl_seconds

        pipe = self.client.pipeline(transaction=False)
        self._queue_entry_write(pipe, eid, fps, ts, exp_ts, ttl)
        if matched_eid is not None:
            pipe.zadd(self._k_lru(), {str(matched_eid): ts})
        for s_eid in stale_eids:
            pipe.zrem(self._k_lru(), str(s_eid))
            pipe.zrem(self._k_exp(), str(s_eid))
        pipe.zcard(self._k_lru())
        results = pipe.execute()
        total_entries = int(results[-1] or 0)

        run_cleanup = total_entries > self.config.max_entries
        with self._lock:
            self._writes_since_cleanup += 1
            if self._writes_since_cleanup >= self._cleanup_interval:
                self._writes_since_cleanup = 0
                run_cleanup = True

        if run_cleanup:
            self._enforce_bounds(ts)
        return eid

    def _enforce_bounds(self, now: float) -> None:
        # 1. Evict TTL-expired entries in O(log N + k)
        expired_raw = self.client.zrangebyscore(self._k_exp(), "-inf", now)
        if expired_raw:
            exp_eids = [int(_as_str(x)) for x in expired_raw]
            n_exp = self.evict_entries(exp_eids)
            with self._lock:
                self._ttl_expirations += n_exp

        # 2. Enforce global max_entries LRU ceiling
        total = int(self.client.zcard(self._k_lru()) or 0)
        overflow = total - self.config.max_entries
        if overflow > 0:
            oldest_raw = self.client.zrange(self._k_lru(), 0, overflow - 1)
            if oldest_raw:
                self.evict_entries(int(_as_str(x)) for x in oldest_raw)
