"""Storage layer: Stage 3 (Artifacts, Blob Data Plane & Session Memory) & Stage 4 (Prefix Indexes).

Provides:
  - Embedded single-node backends: ``VersionedArtifactStore`` (LRU + SQLite WAL),
    ``BoundedFingerprintIndex`` (64-bit inverted index + atomic snapshots).
  - Multi-Pod shared control-plane backends: ``RedisPrefixIndex``, ``RedisArtifactStore``.
  - Durable content-addressed data-plane blob stores: ``LocalFSBlobStore``,
    ``S3BlobStore``, ``InMemoryBlobStore``.
"""

from .artifact_store import ArtifactRecord, SliceResult, VersionedArtifactStore
from .blob_store import InMemoryBlobStore, LocalFSBlobStore, S3BlobStore
from .fingerprint_index import BatchScheduleResult, BoundedFingerprintIndex, OnlineOrderResult
from .redis_artifact_store import RedisArtifactStore
from .redis_index import RedisPrefixIndex
from .session_memory import CompactionDecision, MemoryEntry, SessionMemoryManager

__all__ = [
    "ArtifactRecord",
    "SliceResult",
    "VersionedArtifactStore",
    "RedisArtifactStore",
    "LocalFSBlobStore",
    "S3BlobStore",
    "InMemoryBlobStore",
    "CompactionDecision",
    "MemoryEntry",
    "SessionMemoryManager",
    "BatchScheduleResult",
    "BoundedFingerprintIndex",
    "RedisPrefixIndex",
    "OnlineOrderResult",
]
