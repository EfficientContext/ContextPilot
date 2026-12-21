"""ContextPilot 1.0 — Modular Context Optimization Package.

Package layout:
  - ``contextpilot.v1.core``      : Ports (Protocols), Config, PolicyRegistry, Telemetry
  - ``contextpilot.v1.ingestion`` : MCPProtocolShield, pluggable StructuredUnitizer
  - ``contextpilot.v1.storage``   : VersionedArtifactStore (SQLite WAL), SessionMemoryManager,
                                    BoundedFingerprintIndex
  - ``contextpilot.v1.dispatch``  : PartitionStrategyRegistry, WireCompilerRegistry, SubtreeDispatcher
  - ``contextpilot.v1.analytics`` : StreamingTraceAnalyzer
  - ``contextpilot.v1.engine``    : Thin DI facade (:class:`ContextPilotEngine`)
"""

from .analytics import StreamingTraceAnalyzer, StreamReport
from .core import (
    DEFAULT_MODEL_PROFILES,
    ArtifactStoreConfig,
    ArtifactStorePort,
    ContentSplitter,
    CP1Config,
    HealthReport,
    HealthStatus,
    IndexConfig,
    LatencyReservoir,
    MetricsRegistry,
    ModelPolicyProfile,
    PartitionStrategy,
    PolicyRegistry,
    PrefixIndexPort,
    RouterConfig,
    SessionMemoryConfig,
    ShieldConfig,
    UnitizerConfig,
    WireCompiler,
    resolve_model_profile,
)
from .dispatch import (
    AnthropicMessagesCompiler,
    CompiledItem,
    ConsistentHashPartitionStrategy,
    ConsistentHashRing,
    LPTPartitionStrategy,
    OpenAIChatCompiler,
    OpenAIResponsesCompiler,
    PartitionStrategyRegistry,
    PrefixTrieBreakpointPlanner,
    SubtreeDispatcher,
    WireCompilerRegistry,
    WorkerBucket,
)
from .engine import BatchOptimizeResponse, ContextPilotEngine, OnlineOptimizeResponse
from .ingestion import (
    ContentKind,
    CsvSplitter,
    DocumentHeadingSplitter,
    JsonSplitter,
    MarkdownTableSplitter,
    MCPProtocolShield,
    PlainTextSplitter,
    PythonAstSplitter,
    SemanticUnit,
    ShieldResult,
    StructuredUnitizer,
    UnitizationResult,
    UnitizerRegistry,
    canonical_json,
)
from .storage import (
    ArtifactRecord,
    BatchScheduleResult,
    BoundedFingerprintIndex,
    CompactionDecision,
    MemoryEntry,
    OnlineOrderResult,
    RedisArtifactStore,
    RedisPrefixIndex,
    SessionMemoryManager,
    SliceResult,
    VersionedArtifactStore,
)

__all__ = [
    # Facade & Core
    "ContextPilotEngine",
    "CP1Config",
    "ShieldConfig",
    "UnitizerConfig",
    "ArtifactStoreConfig",
    "SessionMemoryConfig",
    "IndexConfig",
    "RouterConfig",
    "ModelPolicyProfile",
    "DEFAULT_MODEL_PROFILES",
    "PolicyRegistry",
    "resolve_model_profile",
    "OnlineOptimizeResponse",
    "BatchOptimizeResponse",
    # Ports (Protocols)
    "ContentSplitter",
    "PartitionStrategy",
    "WireCompiler",
    "ArtifactStorePort",
    "PrefixIndexPort",
    # Ingestion
    "MCPProtocolShield",
    "ShieldResult",
    "canonical_json",
    "StructuredUnitizer",
    "UnitizerRegistry",
    "ContentKind",
    "SemanticUnit",
    "UnitizationResult",
    "JsonSplitter",
    "MarkdownTableSplitter",
    "CsvSplitter",
    "PythonAstSplitter",
    "DocumentHeadingSplitter",
    "PlainTextSplitter",
    # Storage & Indexing
    "VersionedArtifactStore",
    "RedisArtifactStore",
    "ArtifactRecord",
    "SliceResult",
    "SessionMemoryManager",
    "MemoryEntry",
    "CompactionDecision",
    "BoundedFingerprintIndex",
    "RedisPrefixIndex",
    "OnlineOrderResult",
    "BatchScheduleResult",
    # Dispatch (Partitioning + Wire Compilers)
    "SubtreeDispatcher",
    "CompiledItem",
    "WorkerBucket",
    "ConsistentHashRing",
    "LPTPartitionStrategy",
    "ConsistentHashPartitionStrategy",
    "PartitionStrategyRegistry",
    "WireCompilerRegistry",
    "OpenAIResponsesCompiler",
    "OpenAIChatCompiler",
    "AnthropicMessagesCompiler",
    "PrefixTrieBreakpointPlanner",
    # Analytics & Telemetry
    "StreamingTraceAnalyzer",
    "StreamReport",
    "MetricsRegistry",
    "LatencyReservoir",
    "HealthReport",
    "HealthStatus",
]
