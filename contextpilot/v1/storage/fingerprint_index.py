"""Stage 4: Bounded-Memory Fingerprint Inverted Index.

Replaces v0.5's unscalable indexing stack:
  - NO full-text dictionary pinned forever in RAM (stores ONLY 64-bit integer
    content fingerprints).
  - NO O(N^2) dense pairwise distance matrix, NO scipy hierarchical linkage,
    NO multiprocessing.Pool fork storms.
  - Strictly bounded LRU + TTL eviction enforcing both ``max_entries`` and
    ``max_memory_bytes``.
  - Online search enforces our empirically verified Prefix-First Selection
    (existing prefix roots strictly beat unordered overlap) and Prefix-Root
    Stability Locking.
  - Batch scheduling runs in O(N * K log K) linear-memory time using frequency-
    canonical prefix ordering (with optional atomic group cohesion) + exact
    Prefix Trie DFS pre-order.
  - Atomic crash-safe snapshot persistence with SHA-256 checksum validation.
"""

from __future__ import annotations

import hashlib
import heapq
import json
import os
import threading
import time
from collections import Counter, defaultdict, OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from ..core.config import IndexConfig


@dataclass
class _IndexEntry:
    entry_id: int
    fingerprints: Tuple[int, ...]
    created_at: float
    expires_at: float
    est_bytes: int
    hit_count: int = 0


@dataclass(frozen=True)
class OnlineOrderResult:
    """Result of online prefix-preserving search & insertion."""

    entry_id: int
    reordered_indices: List[int]
    matched_entry_id: Optional[int]
    matched_prefix_len: int
    root_fingerprint: Optional[int]
    was_reordered: bool


@dataclass(frozen=True)
class BatchScheduleResult:
    """Result of O(N*K log K) batch prefix optimization & DFS scheduling."""

    reordered_indices_per_context: List[List[int]]  # in original input order
    scheduled_order: List[int]  # original context indices in DFS execution order
    subtrees: List[List[int]]  # root subtrees of original context indices in DFS order
    root_fingerprints: List[Optional[int]]  # one root fp per subtree
    estimated_prefix_overlap: float  # exact adjacent-window prefix overlap ratio


class BoundedFingerprintIndex:
    """Thread-safe, bounded-memory, zero-full-text fingerprint inverted index."""

    def __init__(self, config: Optional[IndexConfig] = None) -> None:
        self.config = config or IndexConfig()
        self._lock = threading.RLock()

        # Bounded LRU: entry_id -> _IndexEntry
        self._entries: "OrderedDict[int, _IndexEntry]" = OrderedDict()
        # Min-heap of (expires_at, entry_id) for O(log N) amortized TTL eviction
        self._expiry_heap: List[Tuple[float, int]] = []
        self._memory_bytes: int = 0
        self._next_entry_id: int = 1

        # Inverted posting index: fp64 -> set[entry_id]
        self._postings: Dict[int, Set[int]] = defaultdict(set)
        # Prefix-root index: leading fp64 -> set[entry_id]
        self._roots: Dict[int, Set[int]] = defaultdict(set)

        self._evictions: int = 0
        self._ttl_expirations: int = 0
        self._searches: int = 0
        self._prefix_hits: int = 0

    @staticmethod
    def fingerprint_str(text: str) -> int:
        """Fast 64-bit BLAKE2b content fingerprint (8 bytes, zero raw text stored)."""
        return int.from_bytes(
            hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=8).digest(),
            "big",
            signed=False,
        )

    @staticmethod
    def _estimate_entry_bytes(n_fps: int) -> int:
        # Tuple of ints + posting set refs + OrderedDict overhead (conservative)
        return 192 + n_fps * 64

    def search_and_insert(
        self,
        fingerprints: Sequence[int],
        *,
        group_ids: Optional[Sequence[Any]] = None,
        token_lens: Optional[Sequence[int]] = None,
        now: Optional[float] = None,
    ) -> OnlineOrderResult:
        """Find best prefix-sharing cached context, reorder atomically, and insert."""
        with self._lock:
            ts = time.time() if now is None else now
            self._searches += 1
            self._evict_expired_locked(ts)

            n = len(fingerprints)
            if n == 0:
                eid = self._insert_locked((), ts)
                return OnlineOrderResult(
                    entry_id=eid,
                    reordered_indices=[],
                    matched_entry_id=None,
                    matched_prefix_len=0,
                    root_fingerprint=None,
                    was_reordered=False,
                )

            fp_list = list(fingerprints)
            fp_set = set(fp_list)
            tok_map = (
                {fp_list[i]: int(token_lens[i]) for i in range(n)}
                if token_lens is not None and len(token_lens) == n
                else {}
            )

            # 1. Prefix-first candidate retrieval via _roots (guarantees LCP >= 1 beats unordered)
            prefix_candidates: Set[int] = set()
            for fp in fp_set:
                root_eids = self._roots.get(fp)
                if root_eids:
                    for eid in root_eids:
                        prefix_candidates.add(eid)
                        if len(prefix_candidates) >= self.config.max_candidates:
                            break
                if len(prefix_candidates) >= self.config.max_candidates:
                    break

            best_eid: Optional[int] = None
            best_score: Tuple[int, int, int] = (0, 0, 0)  # (lcp_tokens, lcp_items, total_overlap)

            for eid in prefix_candidates:
                entry = self._entries.get(eid)
                if entry is None:
                    continue
                lcp_items = 0
                lcp_tokens = 0
                for fp in entry.fingerprints:
                    if fp in fp_set:
                        lcp_items += 1
                        lcp_tokens += tok_map.get(fp, 1)
                    else:
                        break
                if lcp_items > 0:
                    total_ov = sum(1 for fp in entry.fingerprints if fp in fp_set)
                    cand_score = (lcp_tokens, lcp_items, total_ov)
                    if cand_score > best_score:
                        best_score = cand_score
                        best_eid = eid

            # 2. Fallback to inverted posting index only if NO prefix-root candidate matched
            if best_eid is None and not self.config.lock_prefix_roots:
                cand_counts: Counter = Counter()
                for fp in fp_set:
                    post = self._postings.get(fp)
                    if not post:
                        continue
                    for idx, eid in enumerate(post):
                        if idx >= self.config.max_postings_per_fp:
                            break
                        cand_counts[eid] += 1
                for eid, _ in cand_counts.most_common(self.config.max_candidates):
                    entry = self._entries.get(eid)
                    if entry is None:
                        continue
                    ov = sum(1 for fp in entry.fingerprints if fp in fp_set)
                    score = (0, 0, ov)
                    if score > best_score:
                        best_score = score
                        best_eid = eid

            # 3. Compute reordered index sequence (preserving atomic groups if provided)
            if best_eid is not None:
                matched_entry = self._entries[best_eid]
                matched_entry.hit_count += 1
                self._entries.move_to_end(best_eid)
                self._prefix_hits += 1
                reordered_idx = self._align_to_template(
                    fp_list, matched_entry.fingerprints, group_ids=group_ids
                )
            else:
                reordered_idx = list(range(n))

            reordered_fps = tuple(fp_list[i] for i in reordered_idx)
            matched_prefix_len = 0
            if best_eid is not None:
                tmpl = self._entries[best_eid].fingerprints
                for a, b in zip(reordered_fps, tmpl):
                    if a == b:
                        matched_prefix_len += 1
                    else:
                        break

            new_eid = self._insert_locked(reordered_fps, ts)
            return OnlineOrderResult(
                entry_id=new_eid,
                reordered_indices=reordered_idx,
                matched_entry_id=best_eid,
                matched_prefix_len=matched_prefix_len,
                root_fingerprint=reordered_fps[0] if reordered_fps else None,
                was_reordered=(reordered_idx != list(range(n))),
            )

    @staticmethod
    def _align_to_template(
        fp_list: List[int],
        template_fps: Tuple[int, ...],
        *,
        group_ids: Optional[Sequence[Any]] = None,
    ) -> List[int]:
        """Reorder indices so shared prefix matches template while keeping groups intact."""
        n = len(fp_list)
        if group_ids is None or len(group_ids) != n:
            # Direct chunk-level alignment
            pos_by_fp: Dict[int, List[int]] = defaultdict(list)
            for idx, fp in enumerate(fp_list):
                pos_by_fp[fp].append(idx)
            out: List[int] = []
            used: Set[int] = set()
            for tfp in template_fps:
                bucket = pos_by_fp.get(tfp)
                if bucket:
                    for idx in bucket:
                        if idx not in used:
                            out.append(idx)
                            used.add(idx)
                            break
            for idx in range(n):
                if idx not in used:
                    out.append(idx)
            return out

        # Atomic group-level alignment: keep members of same group_id contiguous
        groups: "OrderedDict[Any, List[int]]" = OrderedDict()
        for idx, gid in enumerate(group_ids):
            groups.setdefault(gid, []).append(idx)

        tmpl_pos = {fp: p for p, fp in enumerate(template_fps)}

        def _group_rank(item: Tuple[Any, List[int]]) -> Tuple[int, int, int]:
            _, idxs = item
            matched_positions = [tmpl_pos[fp_list[i]] for i in idxs if fp_list[i] in tmpl_pos]
            if matched_positions:
                return (0, min(matched_positions), idxs[0])
            return (1, 0, idxs[0])

        ordered_groups = sorted(groups.items(), key=_group_rank)
        out = []
        for _, idxs in ordered_groups:
            # Inside matched group, preserve template order for matched members, then original order
            idxs_sorted = sorted(
                idxs,
                key=lambda i: (0, tmpl_pos[fp_list[i]]) if fp_list[i] in tmpl_pos else (1, i),
            )
            out.extend(idxs_sorted)
        return out

    def reorder_and_schedule_batch(
        self,
        batch_fingerprints: Sequence[Sequence[int]],
        *,
        batch_group_ids: Optional[Sequence[Optional[Sequence[Any]]]] = None,
        batch_token_lens: Optional[Sequence[Optional[Sequence[int]]]] = None,
        record_in_live_index: bool = False,
        now: Optional[float] = None,
    ) -> BatchScheduleResult:
        """O(N * K log K) batch prefix optimization + exact Prefix-Trie DFS scheduling.

        Eliminates v0.5's O(N^2) dense pairwise distance matrix and multiprocessing
        Pool by computing global chunk/group frequencies in linear time, placing
        shared chunks in canonical frequency-descending order (while preserving
        original relevance order for unique tail chunks and respecting atomic
        groups), and building an exact prefix trie traversed in descending-size
        DFS pre-order.
        """
        n_ctx = len(batch_fingerprints)
        if n_ctx == 0:
            return BatchScheduleResult([], [], [], [], 0.0)

        # 1. Global document frequency across the batch (O(sum |C_i|))
        doc_freq: Counter = Counter()
        for ctx in batch_fingerprints:
            for fp in set(ctx):
                doc_freq[fp] += 1

        # 2. Canonical frequency-prefix ordering per context (unique chunks keep orig order)
        reordered_idx_maps: List[List[int]] = []
        reordered_fp_seqs: List[List[int]] = []

        for ci, ctx in enumerate(batch_fingerprints):
            k = len(ctx)
            if k == 0:
                reordered_idx_maps.append([])
                reordered_fp_seqs.append([])
                continue
            gids = batch_group_ids[ci] if (batch_group_ids and ci < len(batch_group_ids)) else None
            tlens = batch_token_lens[ci] if (batch_token_lens and ci < len(batch_token_lens)) else None

            if gids is not None and len(gids) == k:
                # Atomic group ordering: score each group by max/sum shared chunk freq
                groups: "OrderedDict[Any, List[int]]" = OrderedDict()
                for pos, gid in enumerate(gids):
                    groups.setdefault(gid, []).append(pos)

                def _grp_key(item: Tuple[Any, List[int]]) -> Tuple[int, int, int, int]:
                    _, members = item
                    shared_freqs = [doc_freq[ctx[m]] for m in members if doc_freq[ctx[m]] > 1]
                    if shared_freqs:
                        min_fp = min(ctx[m] for m in members if doc_freq[ctx[m]] > 1)
                        return (0, -max(shared_freqs), -sum(shared_freqs), min_fp)
                    return (1, 0, 0, members[0])

                idx_order: List[int] = []
                for _, members in sorted(groups.items(), key=_grp_key):
                    members_sorted = sorted(
                        members,
                        key=lambda p: (
                            (0, -doc_freq[ctx[p]], -(tlens[p] if tlens else 0), ctx[p])
                            if doc_freq[ctx[p]] > 1
                            else (1, 0, 0, p)
                        ),
                    )
                    idx_order.extend(members_sorted)
            else:
                idx_order = sorted(
                    range(k),
                    key=lambda p: (
                        (0, -doc_freq[ctx[p]], -(tlens[p] if tlens else 0), ctx[p])
                        if doc_freq[ctx[p]] > 1
                        else (1, 0, 0, p)
                    ),
                )

            reordered_idx_maps.append(idx_order)
            reordered_fp_seqs.append([ctx[p] for p in idx_order])

        # 3. Exact Prefix Trie construction + smallest-child-first DFS pre-order.
        # Within each root subtree, visiting smaller/shallower child branches before
        # large deep subtrees is Pareto-dominant:
        #   - On page-granular Radix caches (SGLang/vLLM/OpenAI/Anthropic/Flash),
        #     cache hit rate is mathematically identical to largest-first DFS.
        #   - On lazy-LCP-checkpoint caches (e.g. DeepSeek V4 Pro), shallow branch
        #     forks publish prefix checkpoints before large subtrees execute,
        #     nearly doubling realized cache hits with zero extra API calls.
        root: Dict[str, Any] = {"children": {}, "indices": [], "size": 0}
        empty_indices: List[int] = []
        for ci, seq in enumerate(reordered_fp_seqs):
            if not seq:
                empty_indices.append(ci)
                continue
            node = root
            node["size"] += 1
            for fp in seq:
                child = node["children"].get(fp)
                if child is None:
                    child = {"children": {}, "indices": [], "size": 0}
                    node["children"][fp] = child
                node = child
                node["size"] += 1
            node["indices"].append(ci)

        def _dfs(node: Dict[str, Any], out: List[int]) -> None:
            if node["indices"]:
                out.extend(sorted(node["indices"]))
            # Ascending subtree size inside each root subtree (smallest-branch-first)
            children_sorted = sorted(
                node["children"].items(), key=lambda kv: (kv[1]["size"], kv[0])
            )
            for _, child in children_sorted:
                _dfs(child, out)

        subtrees: List[List[int]] = []
        root_fps: List[Optional[int]] = []
        scheduled_order: List[int] = []

        # Root subtrees remain descending by size for optimal LPT worker bin-packing
        for rfp, child in sorted(root["children"].items(), key=lambda kv: (-kv[1]["size"], kv[0])):
            st: List[int] = []
            _dfs(child, st)
            if st:
                subtrees.append(st)
                root_fps.append(rfp)
                scheduled_order.extend(st)

        if empty_indices:
            subtrees.append(sorted(empty_indices))
            root_fps.append(None)
            scheduled_order.extend(sorted(empty_indices))

        # 4. Exact window-64 prefix overlap measurement over scheduled order
        overlap = self._measure_window_prefix_overlap(
            [reordered_fp_seqs[ci] for ci in scheduled_order], window=64
        )

        # Optionally warm the live index with scheduled contexts
        if record_in_live_index:
            with self._lock:
                ts = time.time() if now is None else now
                for ci in scheduled_order:
                    self._insert_locked(tuple(reordered_fp_seqs[ci]), ts)

        return BatchScheduleResult(
            reordered_indices_per_context=reordered_idx_maps,
            scheduled_order=scheduled_order,
            subtrees=subtrees,
            root_fingerprints=root_fps,
            estimated_prefix_overlap=round(overlap, 4),
        )

    @staticmethod
    def _measure_window_prefix_overlap(
        seqs: Sequence[Sequence[int]], window: int = 64
    ) -> float:
        total = 0
        shared = 0
        recent: List[Sequence[int]] = []
        for seq in seqs:
            total += len(seq)
            best = 0
            for prev in recent:
                lcp = 0
                for a, b in zip(seq, prev):
                    if a == b:
                        lcp += 1
                    else:
                        break
                if lcp > best:
                    best = lcp
            shared += best
            recent.append(seq)
            if len(recent) > window:
                recent.pop(0)
        return (shared / total) if total > 0 else 0.0

    def save_snapshot(self, path: Optional[Path] = None) -> Path:
        """Atomically persist index fingerprints + SHA-256 checksum via tmp+os.replace."""
        target = Path(path or self.config.snapshot_path or "")
        if not str(target):
            raise ValueError("No snapshot path provided or configured")
        target.parent.mkdir(parents=True, exist_ok=True)

        with self._lock:
            payload = {
                "schema_version": 1,
                "saved_at": time.time(),
                "next_entry_id": self._next_entry_id,
                "entries": [
                    {
                        "id": e.entry_id,
                        "fps": list(e.fingerprints),
                        "created_at": e.created_at,
                        "expires_at": e.expires_at,
                        "hits": e.hit_count,
                    }
                    for e in self._entries.values()
                ],
            }
        body = json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        checksum = hashlib.sha256(body).hexdigest()
        envelope = json.dumps({"sha256": checksum, "payload": payload}, separators=(",", ":"))

        tmp = target.with_suffix(target.suffix + ".tmp")
        with open(tmp, "w", encoding="utf-8") as fh:
            fh.write(envelope)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, target)
        return target

    def load_snapshot(self, path: Optional[Path] = None, *, now: Optional[float] = None) -> int:
        """Load and checksum-verify an index snapshot; raises ValueError on corruption."""
        target = Path(path or self.config.snapshot_path or "")
        if not target.exists():
            return 0
        raw = target.read_text(encoding="utf-8")
        env = json.loads(raw)
        expected_sha = env.get("sha256", "")
        payload = env.get("payload")
        if not isinstance(payload, dict):
            raise ValueError("Corrupted snapshot: missing payload object")
        actual_sha = hashlib.sha256(
            json.dumps(payload, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest()
        if actual_sha != expected_sha:
            raise ValueError(
                f"Snapshot checksum mismatch: expected {expected_sha}, got {actual_sha}"
            )

        ts = time.time() if now is None else now
        loaded = 0
        with self._lock:
            self._clear_locked()
            self._next_entry_id = max(1, int(payload.get("next_entry_id", 1)))
            for rec in payload.get("entries", []):
                if float(rec["expires_at"]) <= ts:
                    continue
                fps = tuple(int(x) for x in rec["fps"])
                eid = int(rec["id"])
                est_b = self._estimate_entry_bytes(len(fps))
                self._enforce_bounds_locked(est_b)
                entry = _IndexEntry(
                    entry_id=eid,
                    fingerprints=fps,
                    created_at=float(rec["created_at"]),
                    expires_at=float(rec["expires_at"]),
                    est_bytes=est_b,
                    hit_count=int(rec.get("hits", 0)),
                )
                self._attach_entry_locked(entry)
                if eid >= self._next_entry_id:
                    self._next_entry_id = eid + 1
                loaded += 1
        return loaded

    def stats(self) -> Dict[str, Any]:
        with self._lock:
            return {
                "entries": len(self._entries),
                "max_entries": self.config.max_entries,
                "memory_bytes": self._memory_bytes,
                "max_memory_bytes": self.config.max_memory_bytes,
                "unique_fingerprints": len(self._postings),
                "unique_roots": len(self._roots),
                "searches": self._searches,
                "prefix_hits": self._prefix_hits,
                "evictions": self._evictions,
                "ttl_expirations": self._ttl_expirations,
            }

    def clear(self) -> None:
        with self._lock:
            self._clear_locked()

    # ---- internal helpers (caller holds self._lock) ----

    def _clear_locked(self) -> None:
        self._entries.clear()
        self._expiry_heap.clear()
        self._postings.clear()
        self._roots.clear()
        self._memory_bytes = 0

    def _insert_locked(self, fps: Tuple[int, ...], now: float) -> int:
        est_b = self._estimate_entry_bytes(len(fps))
        self._enforce_bounds_locked(est_b)
        eid = self._next_entry_id
        self._next_entry_id += 1
        entry = _IndexEntry(
            entry_id=eid,
            fingerprints=fps,
            created_at=now,
            expires_at=now + self.config.ttl_seconds,
            est_bytes=est_b,
        )
        self._attach_entry_locked(entry)
        return eid

    def _attach_entry_locked(self, entry: _IndexEntry) -> None:
        self._entries[entry.entry_id] = entry
        heapq.heappush(self._expiry_heap, (entry.expires_at, entry.entry_id))
        self._memory_bytes += entry.est_bytes
        if entry.fingerprints:
            self._roots[entry.fingerprints[0]].add(entry.entry_id)
            for fp in set(entry.fingerprints):
                self._postings[fp].add(entry.entry_id)
        if len(self._expiry_heap) > 2 * max(len(self._entries), 64):
            self._expiry_heap = [
                (e.expires_at, e.entry_id) for e in self._entries.values()
            ]
            heapq.heapify(self._expiry_heap)

    def _detach_entry_locked(self, entry: _IndexEntry) -> None:
        self._memory_bytes = max(0, self._memory_bytes - entry.est_bytes)
        if entry.fingerprints:
            rset = self._roots.get(entry.fingerprints[0])
            if rset is not None:
                rset.discard(entry.entry_id)
                if not rset:
                    del self._roots[entry.fingerprints[0]]
            for fp in set(entry.fingerprints):
                pset = self._postings.get(fp)
                if pset is not None:
                    pset.discard(entry.entry_id)
                    if not pset:
                        del self._postings[fp]

    def _evict_expired_locked(self, now: float) -> None:
        """Amortized O(log N) TTL eviction using lazy-tombstone min-heap."""
        while self._expiry_heap and self._expiry_heap[0][0] <= now:
            _, eid = heapq.heappop(self._expiry_heap)
            entry = self._entries.get(eid)
            if entry is not None and entry.expires_at <= now:
                self._entries.pop(eid)
                self._detach_entry_locked(entry)
                self._ttl_expirations += 1

    def _enforce_bounds_locked(self, incoming_bytes: int) -> None:
        while self._entries and (
            len(self._entries) >= self.config.max_entries
            or self._memory_bytes + incoming_bytes > self.config.max_memory_bytes
        ):
            _, evicted = self._entries.popitem(last=False)
            self._detach_entry_locked(evicted)
            self._evictions += 1
