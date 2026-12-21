"""Stage 5a: Pluggable Subtree Partitioning Strategies.

Strictly decoupled from provider wire formatting. Responsible solely for
mapping whole prefix subtrees to worker queues so sibling contexts sharing a
prefix execute serially within a worker while independent subtrees run in
parallel across workers.
"""

from __future__ import annotations

import bisect
import hashlib
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.interfaces import PartitionStrategy


class ConsistentHashRing:
    """Virtual-node consistent hash ring (BLAKE2b 64-bit) for cache-sticky routing."""

    def __init__(self, num_workers: int, vnodes_per_worker: int = 64) -> None:
        if num_workers < 1:
            raise ValueError("num_workers must be >= 1")
        if vnodes_per_worker < 1:
            raise ValueError("vnodes_per_worker must be >= 1")
        self.num_workers = num_workers
        self.vnodes_per_worker = vnodes_per_worker
        ring: List[Tuple[int, int]] = []
        for w in range(num_workers):
            for vn in range(vnodes_per_worker):
                h = self._hash64(f"cp1-worker:{w}#vn:{vn}")
                ring.append((h, w))
        ring.sort(key=lambda pair: pair[0])
        self._positions = [p for p, _ in ring]
        self._workers = [w for _, w in ring]

    @staticmethod
    def _hash64(key: Any) -> int:
        raw = str(key).encode("utf-8")
        return int.from_bytes(hashlib.blake2b(raw, digest_size=8).digest(), "big")

    def assign(self, key: Any) -> int:
        if self.num_workers == 1:
            return 0
        h = self._hash64(key)
        idx = bisect.bisect_right(self._positions, h)
        if idx == len(self._positions):
            idx = 0
        return self._workers[idx]


def _init_buckets(num_workers: int, base_cache_key: Optional[str]) -> List[Dict[str, Any]]:
    if num_workers < 1:
        raise ValueError("num_workers must be >= 1")
    return [
        {
            "worker_id": w,
            "prompt_cache_key": f"{base_cache_key}-w{w}" if base_cache_key else None,
            "indices": [],
            "subtree_roots": [],
        }
        for w in range(num_workers)
    ]


class LPTPartitionStrategy:
    """Longest-Processing-Time bin-packing of whole prefix subtrees."""

    @property
    def strategy_name(self) -> str:
        return "lpt"

    def assign_key(self, key: Any, *, num_workers: int) -> int:
        if num_workers < 1:
            raise ValueError("num_workers must be >= 1")
        if num_workers == 1:
            return 0
        h = ConsistentHashRing._hash64(key)
        return h % num_workers

    def assign_subtrees(
        self,
        subtrees: Sequence[Sequence[int]],
        root_fingerprints: Sequence[Optional[int]],
        *,
        num_workers: int,
        base_cache_key: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        buckets = _init_buckets(num_workers, base_cache_key)
        loads = [0] * num_workers
        paired = [(list(st), rfp) for st, rfp in zip(subtrees, root_fingerprints) if st]
        paired.sort(key=lambda item: (-len(item[0]), item[0][0]))
        for st, rfp in paired:
            w = min(range(num_workers), key=lambda k: (loads[k], k))
            buckets[w]["indices"].extend(st)
            buckets[w]["subtree_roots"].append(rfp)
            loads[w] += len(st)
        return [b for b in buckets if b["indices"]]


class ConsistentHashPartitionStrategy:
    """Virtual-node consistent-hash subtree routing (autoscale cache-sticky)."""

    def __init__(self, vnodes_per_worker: int = 64) -> None:
        self.vnodes_per_worker = vnodes_per_worker
        self._rings: Dict[int, ConsistentHashRing] = {}

    @property
    def strategy_name(self) -> str:
        return "consistent_hash"

    def assign_key(self, key: Any, *, num_workers: int) -> int:
        return self.get_ring(num_workers).assign(key)

    def get_ring(self, num_workers: int) -> ConsistentHashRing:
        ring = self._rings.get(num_workers)
        if ring is None:
            ring = ConsistentHashRing(num_workers, self.vnodes_per_worker)
            self._rings[num_workers] = ring
        return ring

    def assign_subtrees(
        self,
        subtrees: Sequence[Sequence[int]],
        root_fingerprints: Sequence[Optional[int]],
        *,
        num_workers: int,
        base_cache_key: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        buckets = _init_buckets(num_workers, base_cache_key)
        ring = self.get_ring(num_workers)
        for st, rfp in zip(subtrees, root_fingerprints):
            if not st:
                continue
            key = f"root:{rfp}" if rfp is not None else f"empty:{st[0]}"
            w = ring.assign(key)
            buckets[w]["indices"].extend(st)
            buckets[w]["subtree_roots"].append(rfp)
        return [b for b in buckets if b["indices"]]


class PartitionStrategyRegistry:
    """Extensible registry of :class:`PartitionStrategy` implementations."""

    def __init__(self) -> None:
        self._strategies: Dict[str, PartitionStrategy] = {}

    def register(self, strategy: PartitionStrategy) -> None:
        self._strategies[strategy.strategy_name] = strategy

    def get(self, name: str) -> PartitionStrategy:
        found = self._strategies.get(name)
        if found is None:
            raise KeyError(
                f"Unknown partition strategy {name!r}; registered={sorted(self._strategies)}"
            )
        return found

    def names(self) -> List[str]:
        return sorted(self._strategies.keys())

    @classmethod
    def default(cls, *, vnodes_per_worker: int = 64) -> "PartitionStrategyRegistry":
        reg = cls()
        reg.register(LPTPartitionStrategy())
        reg.register(ConsistentHashPartitionStrategy(vnodes_per_worker=vnodes_per_worker))
        return reg
