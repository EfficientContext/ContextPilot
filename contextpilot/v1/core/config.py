"""Typed, validated configuration and extensible PolicyRegistry for ContextPilot 1.0."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple


@dataclass(frozen=True)
class ModelPolicyProfile:
    """Cost and prefix-reordering policy profile for a target LLM/provider.

    Note: ``provider`` is an open string key resolved through
    :class:`WireCompilerRegistry` rather than a closed enum, so custom
    providers can be registered without modifying core config classes.
    """

    name: str
    provider: str = "openai_responses"
    allow_chunk_reorder: bool = True
    min_shared_tokens: int = 1024
    input_uncached_per_m: float = 2.00
    cache_read_per_m: float = 0.10
    cache_write_surcharge_per_m: float = 0.00
    output_per_m: float = 10.00
    max_cache_breakpoints: int = 3

    def __post_init__(self) -> None:
        if not self.provider or not isinstance(self.provider, str):
            raise ValueError("provider must be a non-empty string")
        if self.min_shared_tokens < 0:
            raise ValueError("min_shared_tokens must be >= 0")
        if self.input_uncached_per_m < 0 or self.cache_read_per_m < 0 or self.output_per_m < 0:
            raise ValueError("Token pricing rates must be >= 0")
        if self.cache_write_surcharge_per_m < 0:
            raise ValueError("cache_write_surcharge_per_m must be >= 0")
        if self.max_cache_breakpoints < 0:
            raise ValueError("max_cache_breakpoints must be >= 0")

    @property
    def cache_discount_ratio(self) -> float:
        if self.input_uncached_per_m <= 0:
            return 0.0
        return max(0.0, 1.0 - (self.cache_read_per_m / self.input_uncached_per_m))


DEFAULT_MODEL_PROFILES: Dict[str, ModelPolicyProfile] = {
    "gpt-6.3-astra": ModelPolicyProfile(
        name="gpt-6.3-astra",
        provider="openai_responses",
        allow_chunk_reorder=True,
        min_shared_tokens=2048,
        input_uncached_per_m=8.00,
        cache_read_per_m=0.40,
        cache_write_surcharge_per_m=0.00,
        output_per_m=40.00,
        max_cache_breakpoints=0,
    ),
    "gpt-6.2-sol": ModelPolicyProfile(
        name="gpt-6.2-sol",
        provider="openai_responses",
        allow_chunk_reorder=True,
        min_shared_tokens=2048,
        input_uncached_per_m=2.00,
        cache_read_per_m=0.10,
        cache_write_surcharge_per_m=0.00,
        output_per_m=10.00,
        max_cache_breakpoints=0,
    ),
    "claude-sonnet-5": ModelPolicyProfile(
        name="claude-sonnet-5",
        provider="anthropic_messages",
        allow_chunk_reorder=True,
        min_shared_tokens=1024,
        input_uncached_per_m=2.00,
        cache_read_per_m=0.20,
        cache_write_surcharge_per_m=0.50,
        output_per_m=10.00,
        max_cache_breakpoints=3,
    ),
    "claude-opus-5-5": ModelPolicyProfile(
        name="claude-opus-5-5",
        provider="anthropic_messages",
        allow_chunk_reorder=True,
        min_shared_tokens=1024,
        input_uncached_per_m=4.00,
        cache_read_per_m=0.20,
        cache_write_surcharge_per_m=1.00,
        output_per_m=20.00,
        max_cache_breakpoints=3,
    ),
    "deepseek-v4-pro": ModelPolicyProfile(
        name="deepseek-v4-pro",
        provider="deepseek_chat",
        allow_chunk_reorder=True,
        min_shared_tokens=1024,
        input_uncached_per_m=0.55,
        cache_read_per_m=0.30,
        cache_write_surcharge_per_m=0.00,
        output_per_m=2.00,
        max_cache_breakpoints=0,
    ),
    "deepseek-v4.1-flash": ModelPolicyProfile(
        name="deepseek-v4.1-flash",
        provider="deepseek_chat",
        allow_chunk_reorder=False,
        min_shared_tokens=4096,
        input_uncached_per_m=0.034,
        cache_read_per_m=0.013,
        cache_write_surcharge_per_m=0.00,
        output_per_m=0.55,
        max_cache_breakpoints=0,
    ),
}


class PolicyRegistry:
    """Extensible registry resolving model names to :class:`ModelPolicyProfile`."""

    def __init__(
        self,
        profiles: Optional[Dict[str, ModelPolicyProfile]] = None,
        *,
        default_provider: str = "openai_responses",
    ) -> None:
        self._exact: Dict[str, ModelPolicyProfile] = dict(profiles or {})
        self._matchers: List[Tuple[Callable[[str], bool], Callable[[str], ModelPolicyProfile]]] = []
        self._default_provider = default_provider

    def register(self, profile: ModelPolicyProfile) -> None:
        self._exact[profile.name] = profile

    def register_matcher(
        self,
        predicate: Callable[[str], bool],
        factory: Callable[[str], ModelPolicyProfile],
    ) -> None:
        self._matchers.append((predicate, factory))

    def resolve(self, model_name: Optional[str]) -> ModelPolicyProfile:
        if model_name:
            if model_name in self._exact:
                return self._exact[model_name]
            for pred, factory in self._matchers:
                if pred(model_name):
                    return factory(model_name)
        return ModelPolicyProfile(name=model_name or "default", provider=self._default_provider)

    @classmethod
    def default(cls, extra_profiles: Tuple[ModelPolicyProfile, ...] = ()) -> "PolicyRegistry":
        reg = cls(DEFAULT_MODEL_PROFILES)
        for p in extra_profiles:
            reg.register(p)
        reg.register_matcher(
            lambda m: "claude" in m.lower() or "anthropic" in m.lower(),
            lambda m: ModelPolicyProfile(name=m, provider="anthropic_messages"),
        )
        reg.register_matcher(
            lambda m: "deepseek" in m.lower() and "flash" in m.lower(),
            lambda m: ModelPolicyProfile(
                name=m,
                provider="deepseek_chat",
                allow_chunk_reorder=False,
                input_uncached_per_m=0.034,
                cache_read_per_m=0.013,
                output_per_m=0.55,
            ),
        )
        reg.register_matcher(
            lambda m: "deepseek" in m.lower(),
            lambda m: ModelPolicyProfile(
                name=m,
                provider="deepseek_chat",
                input_uncached_per_m=0.55,
                cache_read_per_m=0.30,
                output_per_m=2.00,
            ),
        )
        return reg


def resolve_model_profile(
    model_name: Optional[str],
    custom_profiles: Optional[Dict[str, ModelPolicyProfile]] = None,
) -> ModelPolicyProfile:
    """Convenience helper backed by :meth:`PolicyRegistry.default`."""
    reg = PolicyRegistry.default(tuple(custom_profiles.values()) if custom_profiles else ())
    return reg.resolve(model_name)


@dataclass(frozen=True)
class ShieldConfig:
    """Configuration for Stage 1: MCP Protocol Prefix Shield."""

    core_tool_names: Tuple[str, ...] = ()
    max_inline_tools: int = 16
    strip_volatile_keys: Tuple[str, ...] = (
        "timestamp",
        "ts",
        "date",
        "request_id",
        "trace_id",
        "span_id",
        "correlation_id",
        "nonce",
        "x_request_id",
    )
    scrub_inline_timestamps: bool = True
    scrub_inline_uuids: bool = True
    inject_search_tool_for_cold: bool = True

    def __post_init__(self) -> None:
        if self.max_inline_tools < 1:
            raise ValueError("max_inline_tools must be >= 1")


@dataclass(frozen=True)
class UnitizerConfig:
    """Configuration for Stage 2: Type-Aware Structured Unitizer."""

    max_unit_chars: int = 4000
    min_unit_chars: int = 128
    chars_per_token: float = 4.0
    bind_table_headers: bool = True
    preserve_atomic_json_objects: bool = True

    def __post_init__(self) -> None:
        if self.max_unit_chars < 256:
            raise ValueError("max_unit_chars must be >= 256")
        if self.min_unit_chars < 1 or self.min_unit_chars > self.max_unit_chars:
            raise ValueError("min_unit_chars must be in [1, max_unit_chars]")
        if self.chars_per_token <= 0:
            raise ValueError("chars_per_token must be > 0")


@dataclass(frozen=True)
class ArtifactStoreConfig:
    """Configuration for Stage 3 Storage: Bounded LRU + optional SQLite WAL Store."""

    max_memory_bytes: int = 64 * 1024 * 1024
    max_entries: int = 10_000
    ttl_seconds: float = 86_400.0
    db_path: Optional[Path] = None
    wal_synchronous: str = "NORMAL"

    def __post_init__(self) -> None:
        if self.max_memory_bytes < 64 * 1024:
            raise ValueError("max_memory_bytes must be >= 65536 (64 KiB)")
        if self.max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if self.ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        if self.wal_synchronous not in ("NORMAL", "FULL", "OFF"):
            raise ValueError("wal_synchronous must be NORMAL, FULL, or OFF")


@dataclass(frozen=True)
class SessionMemoryConfig:
    """Configuration for Stage 3 Memory: Two-Tier Prefix-Frozen Memory & Compactor."""

    spill_threshold_chars: int = 4096
    preview_chars: int = 320
    enable_exact_block_dedup: bool = True
    enable_line_cdc: bool = False
    max_sessions: int = 4096
    compaction_safety_margin: float = 1.15

    def __post_init__(self) -> None:
        if self.spill_threshold_chars < 256:
            raise ValueError("spill_threshold_chars must be >= 256")
        if self.preview_chars < 32:
            raise ValueError("preview_chars must be >= 32")
        if self.max_sessions < 1:
            raise ValueError("max_sessions must be >= 1")
        if self.compaction_safety_margin < 1.0:
            raise ValueError("compaction_safety_margin must be >= 1.0")


@dataclass(frozen=True)
class IndexConfig:
    """Configuration for Stage 4: Bounded Fingerprint Inverted Index."""

    max_entries: int = 20_000
    max_memory_bytes: int = 64 * 1024 * 1024
    ttl_seconds: float = 3600.0
    max_postings_per_fp: int = 2048
    max_candidates: int = 256
    lock_prefix_roots: bool = True
    snapshot_path: Optional[Path] = None

    def __post_init__(self) -> None:
        if self.max_entries < 1:
            raise ValueError("max_entries must be >= 1")
        if self.max_memory_bytes < 64 * 1024:
            raise ValueError("max_memory_bytes must be >= 65536 (64 KiB)")
        if self.ttl_seconds <= 0:
            raise ValueError("ttl_seconds must be > 0")
        if self.max_postings_per_fp < 1:
            raise ValueError("max_postings_per_fp must be >= 1")
        if self.max_candidates < 1:
            raise ValueError("max_candidates must be >= 1")


@dataclass(frozen=True)
class RouterConfig:
    """Configuration for Stage 5: Partitioning Strategy & Wire Compilation."""

    num_workers: int = 4
    vnodes_per_worker: int = 64
    routing_mode: str = "lpt"  # key resolved via PartitionStrategyRegistry
    include_relevance_hint: str = "if_reordered"
    base_cache_key: Optional[str] = "cp1"

    def __post_init__(self) -> None:
        if self.num_workers < 1:
            raise ValueError("num_workers must be >= 1")
        if self.vnodes_per_worker < 1:
            raise ValueError("vnodes_per_worker must be >= 1")
        if not self.routing_mode or not isinstance(self.routing_mode, str):
            raise ValueError("routing_mode must be a non-empty string")
        if self.include_relevance_hint not in ("if_reordered", "always", "never"):
            raise ValueError(
                "include_relevance_hint must be 'if_reordered', 'always', or 'never'"
            )


@dataclass(frozen=True)
class CP1Config:
    """Top-level immutable configuration for :class:`ContextPilotEngine`."""

    shield: ShieldConfig = field(default_factory=ShieldConfig)
    unitizer: UnitizerConfig = field(default_factory=UnitizerConfig)
    artifact_store: ArtifactStoreConfig = field(default_factory=ArtifactStoreConfig)
    session_memory: SessionMemoryConfig = field(default_factory=SessionMemoryConfig)
    index: IndexConfig = field(default_factory=IndexConfig)
    router: RouterConfig = field(default_factory=RouterConfig)
    fail_open: bool = True
    latency_budget_ms: float = 250.0
    custom_profiles: Tuple[ModelPolicyProfile, ...] = ()

    def __post_init__(self) -> None:
        if self.latency_budget_ms <= 0:
            raise ValueError("latency_budget_ms must be > 0")

    def build_policy_registry(self) -> PolicyRegistry:
        return PolicyRegistry.default(self.custom_profiles)

    @classmethod
    def for_embedded(cls, db_path: Optional[Path] = None) -> "CP1Config":
        return cls(
            artifact_store=ArtifactStoreConfig(
                max_memory_bytes=32 * 1024 * 1024,
                max_entries=5_000,
                db_path=db_path,
            ),
            index=IndexConfig(
                max_entries=20_000,
                max_memory_bytes=32 * 1024 * 1024,
            ),
            fail_open=True,
        )

    @classmethod
    def for_production(
        cls,
        state_dir: Path,
        *,
        num_workers: int = 8,
        routing_mode: str = "consistent_hash",
    ) -> "CP1Config":
        state_dir = Path(state_dir)
        return cls(
            artifact_store=ArtifactStoreConfig(
                max_memory_bytes=128 * 1024 * 1024,
                max_entries=50_000,
                db_path=state_dir / "artifacts.sqlite3",
                wal_synchronous="NORMAL",
            ),
            index=IndexConfig(
                max_entries=50_000,
                max_memory_bytes=128 * 1024 * 1024,
                snapshot_path=state_dir / "index_snapshot.json",
            ),
            router=RouterConfig(
                num_workers=num_workers,
                routing_mode=routing_mode,
            ),
            fail_open=True,
            latency_budget_ms=150.0,
        )
