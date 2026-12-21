"""Storage layer: Stage 3 (Artifacts & Session Memory) & Stage 4 (Bounded Fingerprint Index).

Provides both single-node embedded backends (in-memory LRU + SQLite WAL) and
multi-Pod shared Redis backends (``RedisPrefixIndex``, ``RedisArtifactStore``).
"""

from .artifact_store import ArtifactRecord, SliceResult, VersionedArtifactStore
from .fingerprint_index import BatchScheduleResult, BoundedFingerprintIndex, OnlineOrderResult
from .redis_artifact_store import RedisArtifactStore
from .redis_index import RedisPrefixIndex
from .session_memory import CompactionDecision, MemoryEntry, SessionMemoryManager

__all__ = [
    "ArtifactRecord",
    "SliceResult",
    "VersionedArtifactStore",
    "RedisArtifactStore",
    "CompactionDecision",
    "MemoryEntry",
    "SessionMemoryManager",
    "BatchScheduleResult",
    "BoundedFingerprintIndex",
    "RedisPrefixIndex",
    "OnlineOrderResult",
]
