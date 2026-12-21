# ContextPilot 1.0 Architecture

`contextpilot.v1` is a zero-heavy-dependency (pure Python stdlib), thread-safe, fail-open, resource-bounded context optimization package organized into five cohesive domain subpackages with explicit `Protocol` ports and pluggable registries.

---

## 1. Layered Package Layout

```text
contextpilot/v1/
├── __init__.py                 # Public facade exports
├── engine.py                   # Thin DI orchestration facade (ContextPilotEngine)
├── core/                       # Shared contracts, configs, presets, observability
│   ├── interfaces.py           # Explicit Protocols (ContentSplitter, PartitionStrategy, WireCompiler, BlobStorePort, Ports)
│   ├── config.py               # Pure validated immutable schemas (CP1Config, DispatchConfig, PolicyRegistry)
│   ├── presets.py              # Isolated empirical model policy presets + external JSON loader
│   └── telemetry.py            # MetricsRegistry, LatencyReservoir, HealthReport, Prometheus text
├── ingestion/                  # Stages ① & ②: Request normalization & semantic chunking
│   ├── shield.py               # MCPProtocolShield (canonical JSON, noise scrubbing, cold MCP isolation)
│   └── unitizer.py             # Pluggable ContentSplitter plugins + UnitizerRegistry
├── storage/                    # Stages ③ & ④: Stateful bounded storage & indexing
│   ├── artifact_store.py       # Single-node bounded LRU + durable SQLite WAL VersionedArtifactStore
│   ├── blob_store.py           # Durable content-addressed data plane (LocalFSBlobStore, S3BlobStore)
│   ├── session_memory.py       # Prefix-frozen append-only SessionMemoryManager + break-even compactor
│   ├── fingerprint_index.py    # Single-node 64-bit BoundedFingerprintIndex + O(log N) TTL heap + SHA-256 snapshots
│   ├── redis_index.py          # Multi-Pod shared ephemeral control-plane RedisPrefixIndex (PrefixIndexPort)
│   └── redis_artifact_store.py # Multi-Pod tiered Redis metadata + BlobStorePort offload (ArtifactStorePort)
├── dispatch/                   # Stage ⑤: Strictly decoupled Partitioning & Wire Compilation
│   ├── __init__.py             # SubtreeDispatcher (delegates online & batch routing to registries)
│   ├── partitioning.py         # ConsistentHashRing, LPTPartitionStrategy, ConsistentHashPartitionStrategy, Registry
│   └── wire/                   # Provider Wire Adapters (Open/Closed Principle)
│       ├── __init__.py         # WireCompilerRegistry
│       ├── openai.py           # OpenAIResponsesCompiler, OpenAIChatCompiler (incl. DeepSeek, no dangling ordinal hints)
│       └── anthropic.py        # AnthropicMessagesCompiler + PrefixTrieBreakpointPlanner
└── analytics/                  # Bounded-memory streaming observability
    └── stream.py               # Single-pass O(W)-RAM StreamingTraceAnalyzer
```

---

## 2. Storage Tier Boundary (Ephemeral Hint vs Durable Truth)

| State Type | Data Nature | Single-Node Embedded | Multi-Pod Stateless Cluster |
| :--- | :--- | :--- | :--- |
| **Prefix Fingerprint Index** | Ephemeral advisory hint (5–60 min TTL; loss = 1 cold start, zero correctness impact) | `BoundedFingerprintIndex` (64-bit RAM LRU + atomic snapshot) | `RedisPrefixIndex` (2–3 pipelined RTTs, ZSET LRU/TTL, zero raw text) |
| **Artifact Version Metadata & Invalidation** | Correctness-critical stale-read control plane (`~200 B/entry`) | `VersionedArtifactStore` (SQLite WAL atomic transaction) | `RedisArtifactStore` control-plane hashes + atomic cross-Pod `is_stale` |
| **Large Artifact Raw Payloads** | Correctness-critical multi-KB/MB tool outputs | SQLite WAL | Offloaded via `BlobStorePort` (`LocalFSBlobStore` / `S3BlobStore`), content-addressed & deduplicated; Redis stores `payload=""` + `blob_uri` only |

---

## 3. Empirical Local Benchmarks (`tracemalloc` & Wall-Clock, Python 3.12)

| Benchmark Workload | Wall-Clock / Latency | Measured Python RAM (`tracemalloc`) | Bounded Resource Proof |
| :--- | :--- | :--- | :--- |
| **Batch 20,000 contexts × 16 chunks** (`320,000` fingerprints) | **`2.709 s`** | **`44.52 MB`** resident (`154.70 MB` peak build) | Zero `O(N²)` matrix, zero `scipy`, zero full-text retention |
| **Online 2,000 `search_and_insert`** against 20,000-entry index | **`0.057 s`** (**`0.029 ms/req`**) | Flat (capped at 20,000 entries) | `96.8%` prefix-match rate; `2,000` LRU evictions |
| **SQLite WAL `VersionedArtifactStore`** (`2,000 × 7.5 KB = 15 MB`, `2 MiB` cap) | **`0.301 s`** (**`0.150 ms/put`**) | **`2.32 MB`** peak | `2,000` durable disk rows, `256` hot RAM entries |
| **Streaming JSONL Trace Analyzer** (`50,000` events, `window=64`) | **`8.312 s`** (`6,016 ev/s`) | **`0.16 MB`** peak | Strictly `O(W)` constant memory |
