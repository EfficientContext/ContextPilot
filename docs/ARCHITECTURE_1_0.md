# ContextPilot 1.0 Architecture

`contextpilot.v1` is a zero-heavy-dependency (pure Python stdlib), thread-safe, fail-open, resource-bounded context optimization package organized into five cohesive domain subpackages with explicit `Protocol` ports and pluggable registries (zero hardcoded provider or splitter `if/elif` chains).

---

## 1. Layered Package Layout

```text
contextpilot/v1/
├── __init__.py                 # Public facade exports
├── engine.py                   # Thin DI orchestration facade (ContextPilotEngine)
├── core/                       # Shared contracts, configs, policies, observability
│   ├── interfaces.py           # Explicit Protocols (ContentSplitter, PartitionStrategy, WireCompiler, Ports)
│   ├── config.py               # Validated immutable configs + extensible PolicyRegistry
│   └── telemetry.py            # MetricsRegistry, LatencyReservoir, HealthReport, Prometheus text
├── ingestion/                  # Stages ① & ②: Request normalization & semantic chunking
│   ├── shield.py               # MCPProtocolShield (canonical JSON, noise scrubbing, cold MCP isolation)
│   └── unitizer.py             # Pluggable ContentSplitter plugins + UnitizerRegistry
├── storage/                    # Stages ③ & ④: Stateful bounded storage & indexing
│   ├── artifact_store.py       # Bounded LRU + durable SQLite WAL VersionedArtifactStore
│   ├── session_memory.py       # Prefix-frozen append-only SessionMemoryManager + break-even compactor
│   ├── fingerprint_index.py    # 64-bit BoundedFingerprintIndex + O(log N) TTL heap + SHA-256 snapshots
│   ├── redis_index.py          # Multi-Pod shared RedisPrefixIndex (PrefixIndexPort)
│   └── redis_artifact_store.py # Multi-Pod shared RedisArtifactStore (ArtifactStorePort)
├── dispatch/                   # Stage ⑤: Strictly decoupled Partitioning & Wire Compilation
│   ├── __init__.py             # SubtreeDispatcher (composes Partition + Wire registries)
│   ├── partitioning.py         # ConsistentHashRing, LPTPartitionStrategy, ConsistentHashPartitionStrategy, Registry
│   └── wire/                   # Provider Wire Adapters (Open/Closed Principle)
│       ├── __init__.py         # WireCompilerRegistry
│       ├── openai.py           # OpenAIResponsesCompiler, OpenAIChatCompiler (incl. DeepSeek)
│       └── anthropic.py        # AnthropicMessagesCompiler + PrefixTrieBreakpointPlanner
└── analytics/                  # Bounded-memory streaming observability
    └── stream.py               # Single-pass O(W)-RAM StreamingTraceAnalyzer
```

---

## 2. Why Every Extension Point Is Non-Ad-Hoc

| Concern | Old Flat Pattern (Removed) | Modular 1.0 Extension Point |
| :--- | :--- | :--- |
| **Provider Wire Format** | Hardcoded `if provider == "anthropic"...` inside `router.py` | Implement `WireCompiler` protocol and call `WireCompilerRegistry.register(...)` |
| **Subtree Partitioning** | Mixed into `router.py` with `if mode == "consistent_hash"...` | Implement `PartitionStrategy` protocol and call `PartitionStrategyRegistry.register(...)` |
| **Content Unitization** | `if kind == JSON ... elif kind == CSV ...` in `unitizer.py` | Implement `ContentSplitter` protocol and call `UnitizerRegistry.register(...)` |
| **Model Policy Rules** | Inline string matching inside helper function | Register exact profiles or predicates in `PolicyRegistry` |
| **Engine Composition** | Tightly coupled concrete construction | Full Dependency Injection in `ContextPilotEngine(...)` |

---

## 3. Empirical Local Benchmarks (`tracemalloc` & Wall-Clock, Python 3.12)

| Benchmark Workload | Wall-Clock / Latency | Measured Python RAM (`tracemalloc`) | Bounded Resource Proof |
| :--- | :--- | :--- | :--- |
| **Batch 20,000 contexts × 16 chunks** (`320,000` fingerprints) | **`2.709 s`** | **`44.52 MB`** resident (`154.70 MB` peak build) | Zero `O(N²)` matrix, zero `scipy`, zero full-text retention |
| **Online 2,000 `search_and_insert`** against 20,000-entry index | **`0.057 s`** (**`0.029 ms/req`**) | Flat (capped at 20,000 entries) | `96.8%` prefix-match rate; `2,000` LRU evictions |
| **SQLite WAL `VersionedArtifactStore`** (`2,000 × 7.5 KB = 15 MB`, `2 MiB` cap) | **`0.301 s`** (**`0.150 ms/put`**) | **`2.32 MB`** peak | `2,000` durable disk rows, `256` hot RAM entries |
| **Streaming JSONL Trace Analyzer** (`50,000` events, `window=64`) | **`8.312 s`** (`6,016 ev/s`) | **`0.16 MB`** peak | Strictly `O(W)` constant memory |
