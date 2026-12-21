"""Thin Dependency-Injected Orchestration Facade for ContextPilot 1.0.

Wires all five layered subpackages through explicit Ports & Registries:
  - ``core``      : Config, PolicyRegistry, Ports (Protocols), Telemetry
  - ``ingestion`` : MCPProtocolShield, pluggable StructuredUnitizer
  - ``storage``   : VersionedArtifactStore (LRU + SQLite WAL), SessionMemoryManager,
                    BoundedFingerprintIndex (64-bit inverted index)
  - ``dispatch``  : SubtreeDispatcher (PartitionStrategyRegistry + WireCompilerRegistry)
  - ``analytics`` : StreamingTraceAnalyzer (bounded O(W) stream processor)

Zero hardcoded provider ``if/elif`` branches live in this facade.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence, Tuple, Union

from .analytics import StreamingTraceAnalyzer, StreamReport
from .core import (
    ArtifactStorePort,
    BlobStorePort,
    CP1Config,
    HealthReport,
    HealthStatus,
    MetricsRegistry,
    PolicyRegistry,
    PrefixIndexPort,
)
from .dispatch import (
    CompiledItem,
    PartitionStrategyRegistry,
    SubtreeDispatcher,
    WireCompilerRegistry,
    WorkerBucket,
)
from .ingestion import (
    ContentKind,
    MCPProtocolShield,
    ShieldResult,
    StructuredUnitizer,
    UnitizationResult,
    UnitizerRegistry,
)
from .storage import (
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

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class OnlineOptimizeResponse:
    compiled: CompiledItem
    order_result: Optional[OnlineOrderResult]
    used_fail_open: bool = False
    fallback_reason: str = ""


@dataclass(frozen=True)
class BatchOptimizeResponse:
    buckets: List[WorkerBucket]
    schedule: Optional[BatchScheduleResult]
    policy_bypassed: bool = False
    used_fail_open: bool = False
    fallback_reason: str = ""


class ContextPilotEngine:
    """Production ContextPilot 1.0 facade with Dependency Injection and fail-open safety."""

    def __init__(
        self,
        config: Optional[CP1Config] = None,
        *,
        policy_registry: Optional[PolicyRegistry] = None,
        shield: Optional[MCPProtocolShield] = None,
        unitizer: Optional[StructuredUnitizer] = None,
        unitizer_registry: Optional[UnitizerRegistry] = None,
        artifact_store: Optional[ArtifactStorePort] = None,
        session_memory: Optional[SessionMemoryManager] = None,
        index: Optional[PrefixIndexPort] = None,
        dispatcher: Optional[SubtreeDispatcher] = None,
        partition_registry: Optional[PartitionStrategyRegistry] = None,
        wire_registry: Optional[WireCompilerRegistry] = None,
        stream_analyzer: Optional[StreamingTraceAnalyzer] = None,
        metrics: Optional[MetricsRegistry] = None,
    ) -> None:
        self.config = config or CP1Config()
        self.policies = policy_registry or self.config.build_policy_registry()
        self.metrics = metrics or MetricsRegistry()

        self.shield = shield or MCPProtocolShield(self.config.shield)
        self.unitizer = unitizer or StructuredUnitizer(
            self.config.unitizer, registry=unitizer_registry
        )
        self.artifact_store: Any = artifact_store or VersionedArtifactStore(
            self.config.artifact_store
        )
        self.session_memory = session_memory or SessionMemoryManager(
            self.artifact_store, self.config.session_memory
        )
        self.index: Any = index or BoundedFingerprintIndex(self.config.index)
        self.dispatcher = dispatcher or SubtreeDispatcher(
            self.config.dispatch,
            partition_registry=partition_registry,
            wire_registry=wire_registry,
        )
        self.stream_analyzer = stream_analyzer or StreamingTraceAnalyzer()

        self._startup_warnings: List[str] = []
        self._closed = False

        if self.config.index.snapshot_path is not None and hasattr(self.index, "load_snapshot"):
            snap_path = Path(self.config.index.snapshot_path)
            if snap_path.exists():
                try:
                    n_loaded = self.index.load_snapshot(snap_path)
                    self.metrics.inc("snapshot_restored_entries_total", n_loaded)
                except Exception as exc:
                    if not self.config.fail_open:
                        raise
                    msg = f"Ignored corrupted index snapshot at {snap_path}: {exc}"
                    logger.warning(msg)
                    self._startup_warnings.append(msg)
                    self.metrics.inc("fail_open_fallback_total")

    @classmethod
    def with_redis(
        cls,
        redis_client: Any,
        config: Optional[CP1Config] = None,
        *,
        key_prefix: str = "cp1",
        node_id: Optional[str] = None,
        share_artifacts: bool = True,
        blob_store: Optional[BlobStorePort] = None,
        **engine_kwargs: Any,
    ) -> "ContextPilotEngine":
        """Create an in-process engine sharing live state via Redis (+ optional durable BlobStore).

        When ``blob_store`` (e.g. :class:`LocalFSBlobStore` or :class:`S3BlobStore`)
        is provided, Redis holds ONLY tiny hot metadata and stale flags while heavy
        artifact payloads are durably offloaded to the content-addressed blob store.
        """
        cfg = config or CP1Config()
        p = key_prefix.rstrip(":")
        r_index = RedisPrefixIndex(
            redis_client, cfg.index, key_prefix=f"{p}:idx", node_id=node_id
        )
        r_store = (
            RedisArtifactStore(
                redis_client,
                cfg.artifact_store,
                key_prefix=f"{p}:art",
                blob_store=blob_store,
            )
            if share_artifacts
            else None
        )
        return cls(cfg, index=r_index, artifact_store=r_store, **engine_kwargs)

    # ---- Lifecycle ----

    def __enter__(self) -> "ContextPilotEngine":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    def close(self, *, save_snapshot: bool = True) -> None:
        if self._closed:
            return
        self._closed = True
        if (
            save_snapshot
            and self.config.index.snapshot_path is not None
            and hasattr(self.index, "save_snapshot")
        ):
            try:
                self.index.save_snapshot(self.config.index.snapshot_path)
            except Exception as exc:
                logger.warning("Failed to save index snapshot on close: %s", exc)
        self.artifact_store.close()

    def snapshot(self, path: Optional[Path] = None) -> Path:
        return self.index.save_snapshot(path)

    def compact(self, *, purge_stale: bool = False) -> Dict[str, int]:
        res = self.artifact_store.compact(purge_stale=purge_stale)
        self.metrics.inc("storage_compactions_total")
        return res

    # ---- Stage 1: Ingestion / Protocol Shield ----

    def shield_request(
        self,
        *,
        system_prompt: str = "",
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        prefix_metadata: Optional[Dict[str, Any]] = None,
    ) -> ShieldResult:
        t0 = time.perf_counter()
        res = self.shield.shield_request(
            system_prompt=system_prompt,
            tools=tools,
            prefix_metadata=prefix_metadata,
        )
        self.metrics.inc("shield_requests_total")
        self.metrics.observe_latency("shield_request", (time.perf_counter() - t0) * 1000.0)
        return res

    # ---- Stage 2: Ingestion / Pluggable Unitizer ----

    def unitize(
        self,
        text: str,
        *,
        source_uri: str = "",
        group_id: Optional[str] = None,
        content_kind: Optional[Union[ContentKind, str]] = None,
    ) -> UnitizationResult:
        t0 = time.perf_counter()
        res = self.unitizer.unitize(
            text,
            source_uri=source_uri,
            group_id=group_id,
            content_kind=content_kind,
        )
        self.metrics.inc("unitize_requests_total")
        self.metrics.inc("units_emitted_total", len(res.units))
        self.metrics.observe_latency("unitize", (time.perf_counter() - t0) * 1000.0)
        return res

    # ---- Stage 3: Storage / Session Memory & Versioned Artifacts ----

    def ingest_tool_result(
        self,
        session_id: str,
        *,
        tool_name: str,
        content: str,
        resource_uri: str = "",
        content_kind: Optional[str] = None,
        turn_index: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> MemoryEntry:
        t0 = time.perf_counter()
        detected = self.unitizer.detect_kind(content, source_uri=resource_uri)
        kind = content_kind or (detected.value if isinstance(detected, ContentKind) else str(detected))
        entry = self.session_memory.ingest_tool_result(
            session_id,
            tool_name=tool_name,
            content=content,
            resource_uri=resource_uri,
            content_kind=kind,
            turn_index=turn_index,
            metadata=metadata,
        )
        self.metrics.inc("tool_results_ingested_total")
        if entry.deduped:
            self.metrics.inc("tool_results_deduped_total")
        if entry.spilled:
            self.metrics.inc("tool_results_spilled_total")
        self.metrics.observe_latency("ingest_tool_result", (time.perf_counter() - t0) * 1000.0)
        return entry

    def read_artifact_slice(
        self, artifact_id: str, start_line: int = 1, end_line: int = 100
    ) -> Optional[SliceResult]:
        self.metrics.inc("artifact_slice_reads_total")
        return self.artifact_store.read_slice(artifact_id, start_line=start_line, end_line=end_line)

    def read_artifact_json_path(self, artifact_id: str, path: str) -> Optional[Tuple[Any, Any]]:
        self.metrics.inc("artifact_json_reads_total")
        return self.artifact_store.read_json_path(artifact_id, path)

    def invalidate_resource(self, session_id: str, resource_uri: str) -> int:
        n = self.session_memory.invalidate_resource(session_id, resource_uri)
        self.metrics.inc("resource_invalidations_total", n)
        return n

    def maybe_compact_session(
        self,
        session_id: str,
        *,
        phase_summary: str,
        remaining_turns: int,
        model: Optional[str] = None,
        force: bool = False,
    ) -> Tuple[CompactionDecision, List[Dict[str, str]]]:
        profile = self.policies.resolve(model)
        decision, msgs = self.session_memory.compact_phase(
            session_id,
            phase_summary=phase_summary,
            remaining_turns=remaining_turns,
            model_profile=profile,
            chars_per_token=self.config.unitizer.chars_per_token,
            force=force,
        )
        self.metrics.inc(
            "session_compactions_applied_total"
            if decision.should_compact
            else "session_compactions_skipped_total"
        )
        return decision, msgs

    # ---- Stages 4 & 5: Index + Dispatch ----

    def optimize_online(
        self,
        docs: Sequence[str],
        query: str,
        *,
        model: Optional[str] = None,
        system_instruction: Optional[str] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        group_ids: Optional[Sequence[Any]] = None,
        token_lens: Optional[Sequence[int]] = None,
        cache_key: Optional[str] = None,
        respect_model_policy: bool = True,
    ) -> OnlineOptimizeResponse:
        t0 = time.perf_counter()
        profile = self.policies.resolve(model)
        orig_docs = list(docs)

        eff_system, eff_tools = self._apply_shield_if_present(system_instruction, tools)

        if respect_model_policy and not profile.allow_chunk_reorder:
            self.metrics.inc("policy_reorder_bypassed_total")
            payload, _ = self.dispatcher.compile_single(
                reordered_docs=orig_docs,
                original_docs=orig_docs,
                query=query,
                profile=profile,
                system_instruction=eff_system,
                tools=eff_tools,
                cache_key=cache_key,
                include_relevance_hint="never",
            )
            self.metrics.observe_latency("optimize_online", (time.perf_counter() - t0) * 1000.0)
            return OnlineOptimizeResponse(
                compiled=CompiledItem(
                    original_index=0,
                    provider=profile.provider,
                    payload=payload,
                    was_reordered=False,
                    policy_bypassed=True,
                ),
                order_result=None,
            )

        try:
            fps = [self.index.fingerprint_str(d) for d in orig_docs]
            order_res = self.index.search_and_insert(
                fps, group_ids=group_ids, token_lens=token_lens
            )
            reordered = [orig_docs[i] for i in order_res.reordered_indices]
            eff_key = (
                cache_key
                if cache_key is not None
                else self.dispatcher.assign_online_cache_key(order_res.root_fingerprint)
            )
            bps: Tuple[int, ...] = (
                (order_res.matched_prefix_len - 1,)
                if (profile.max_cache_breakpoints > 0 and order_res.matched_prefix_len > 0)
                else ()
            )
            payload, was_reordered = self.dispatcher.compile_single(
                reordered_docs=reordered,
                original_docs=orig_docs,
                query=query,
                profile=profile,
                system_instruction=eff_system,
                tools=eff_tools,
                cache_key=eff_key,
                cache_breakpoints=bps,
            )
            self.metrics.inc("online_optimize_total")
            if order_res.matched_prefix_len > 0:
                self.metrics.inc("online_prefix_matches_total")
            self._update_memory_gauges()
            self.metrics.observe_latency("optimize_online", (time.perf_counter() - t0) * 1000.0)
            return OnlineOptimizeResponse(
                compiled=CompiledItem(
                    original_index=0,
                    provider=profile.provider,
                    payload=payload,
                    was_reordered=was_reordered,
                    policy_bypassed=False,
                    cache_breakpoints=bps,
                ),
                order_result=order_res,
            )
        except Exception as exc:
            if not self.config.fail_open:
                raise
            logger.warning("ContextPilotEngine.optimize_online fail-open triggered: %s", exc)
            self.metrics.inc("fail_open_fallback_total")
            payload, _ = self.dispatcher.compile_single(
                reordered_docs=orig_docs,
                original_docs=orig_docs,
                query=query,
                profile=profile,
                system_instruction=system_instruction,
                tools=tools,
                cache_key=cache_key,
                include_relevance_hint="never",
            )
            return OnlineOptimizeResponse(
                compiled=CompiledItem(
                    original_index=0,
                    provider=profile.provider,
                    payload=payload,
                    was_reordered=False,
                    policy_bypassed=False,
                ),
                order_result=None,
                used_fail_open=True,
                fallback_reason=str(exc),
            )

    def optimize_batch(
        self,
        all_docs: Sequence[Sequence[str]],
        all_queries: Sequence[str],
        *,
        model: Optional[str] = None,
        system_instruction: Optional[str] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        batch_group_ids: Optional[Sequence[Optional[Sequence[Any]]]] = None,
        batch_token_lens: Optional[Sequence[Optional[Sequence[int]]]] = None,
        num_workers: Optional[int] = None,
        partition_strategy: Optional[str] = None,
        base_cache_key: Optional[str] = None,
        respect_model_policy: bool = True,
        record_in_live_index: bool = False,
    ) -> BatchOptimizeResponse:
        if len(all_docs) != len(all_queries):
            raise ValueError(
                f"all_docs ({len(all_docs)}) and all_queries ({len(all_queries)}) length mismatch"
            )
        t0 = time.perf_counter()
        profile = self.policies.resolve(model)
        n = len(all_docs)
        if n == 0:
            return BatchOptimizeResponse(buckets=[], schedule=None)

        eff_system, eff_tools = self._apply_shield_if_present(system_instruction, tools)

        if respect_model_policy and not profile.allow_chunk_reorder:
            self.metrics.inc("policy_reorder_bypassed_total", n)
            n_w = num_workers or self.config.dispatch.num_workers
            bkey = base_cache_key if base_cache_key is not None else self.config.dispatch.base_cache_key
            raw_buckets = [
                {
                    "worker_id": w,
                    "prompt_cache_key": f"{bkey}-w{w}" if bkey else None,
                    "indices": list(range(w, n, n_w)),
                    "subtree_roots": [],
                }
                for w in range(n_w)
                if w < n
            ]
            buckets = self.dispatcher.compile_buckets(
                raw_buckets=raw_buckets,
                all_original_docs=all_docs,
                all_reordered_docs=all_docs,
                all_reordered_fps=[[] for _ in range(n)],
                all_queries=all_queries,
                profile=profile,
                system_instruction=eff_system,
                tools=eff_tools,
                policy_bypassed=True,
            )
            self.metrics.observe_latency("optimize_batch", (time.perf_counter() - t0) * 1000.0)
            return BatchOptimizeResponse(buckets=buckets, schedule=None, policy_bypassed=True)

        try:
            fp_cache: Dict[str, int] = {}
            batch_fps: List[List[int]] = []
            for docs in all_docs:
                row: List[int] = []
                for d in docs:
                    fp = fp_cache.get(d)
                    if fp is None:
                        fp = self.index.fingerprint_str(d)
                        fp_cache[d] = fp
                    row.append(fp)
                batch_fps.append(row)

            schedule = self.index.reorder_and_schedule_batch(
                batch_fps,
                batch_group_ids=batch_group_ids,
                batch_token_lens=batch_token_lens,
                record_in_live_index=record_in_live_index,
            )
            all_reordered_docs = [
                [all_docs[i][pos] for pos in schedule.reordered_indices_per_context[i]]
                for i in range(n)
            ]
            all_reordered_fps = [
                [batch_fps[i][pos] for pos in schedule.reordered_indices_per_context[i]]
                for i in range(n)
            ]
            raw_buckets = self.dispatcher.partition(
                schedule.subtrees,
                schedule.root_fingerprints,
                num_workers=num_workers,
                partition_strategy=partition_strategy,
                base_cache_key=base_cache_key,
            )
            buckets = self.dispatcher.compile_buckets(
                raw_buckets=raw_buckets,
                all_original_docs=all_docs,
                all_reordered_docs=all_reordered_docs,
                all_reordered_fps=all_reordered_fps,
                all_queries=all_queries,
                profile=profile,
                system_instruction=eff_system,
                tools=eff_tools,
                policy_bypassed=False,
            )
            self.metrics.inc("batch_optimize_calls_total")
            self.metrics.inc("batch_items_optimized_total", n)
            self.metrics.set_gauge("last_batch_prefix_overlap", schedule.estimated_prefix_overlap)
            self._update_memory_gauges()
            self.metrics.observe_latency("optimize_batch", (time.perf_counter() - t0) * 1000.0)
            return BatchOptimizeResponse(buckets=buckets, schedule=schedule, policy_bypassed=False)
        except Exception as exc:
            if not self.config.fail_open:
                raise
            logger.warning("ContextPilotEngine.optimize_batch fail-open triggered: %s", exc)
            self.metrics.inc("fail_open_fallback_total")
            raw_buckets = [
                {
                    "worker_id": 0,
                    "prompt_cache_key": base_cache_key,
                    "indices": list(range(n)),
                    "subtree_roots": [],
                }
            ]
            buckets = self.dispatcher.compile_buckets(
                raw_buckets=raw_buckets,
                all_original_docs=all_docs,
                all_reordered_docs=all_docs,
                all_reordered_fps=[[] for _ in range(n)],
                all_queries=all_queries,
                profile=profile,
                system_instruction=system_instruction,
                tools=tools,
                policy_bypassed=False,
            )
            return BatchOptimizeResponse(
                buckets=buckets,
                schedule=None,
                used_fail_open=True,
                fallback_reason=str(exc),
            )

    # ---- Analytics & Operability ----

    def analyze_trace_stream(
        self, events: Iterable[Union[Dict[str, Any], str]]
    ) -> StreamReport:
        return self.stream_analyzer.analyze_stream(events)

    def analyze_trace_file(self, path: Union[str, Path]) -> StreamReport:
        return self.stream_analyzer.analyze_jsonl_file(path)

    def _apply_shield_if_present(
        self,
        system_instruction: Optional[str],
        tools: Optional[Sequence[Dict[str, Any]]],
    ) -> Tuple[Optional[str], Optional[Sequence[Dict[str, Any]]]]:
        if not (system_instruction or tools):
            return system_instruction, tools
        shielded = self.shield.shield_request(
            system_prompt=system_instruction or "", tools=tools
        )
        return (shielded.canonical_system or None), (shielded.frozen_core_tools or None)

    def _update_memory_gauges(self) -> None:
        idx_st = self.index.stats()
        art_st = self.artifact_store.stats()
        self.metrics.set_gauge("index_entries", idx_st["entries"])
        self.metrics.set_gauge("index_memory_bytes", idx_st["memory_bytes"])
        self.metrics.set_gauge("artifact_memory_entries", art_st["memory_entries"])
        self.metrics.set_gauge("artifact_memory_bytes", art_st["memory_bytes"])

    def health(self) -> HealthReport:
        self._update_memory_gauges()
        idx_st = self.index.stats()
        art_st = self.artifact_store.stats()
        mem_st = self.session_memory.stats()

        warnings: List[str] = list(self._startup_warnings)
        status = HealthStatus.UNHEALTHY if self._closed else HealthStatus.HEALTHY

        if idx_st.get("reachable") is False or art_st.get("reachable") is False:
            warnings.append("shared storage backend is unreachable")
            if status == HealthStatus.HEALTHY:
                status = HealthStatus.DEGRADED
        if idx_st["memory_bytes"] > 0.90 * idx_st["max_memory_bytes"]:
            warnings.append("index memory usage above 90% of configured cap")
            if status == HealthStatus.HEALTHY:
                status = HealthStatus.DEGRADED
        if self.metrics.get_counter("fail_open_fallback_total") > 0:
            warnings.append(
                f"fail_open fallbacks observed: {self.metrics.get_counter('fail_open_fallback_total')}"
            )
            if status == HealthStatus.HEALTHY:
                status = HealthStatus.DEGRADED

        return HealthReport(
            status=status,
            uptime_seconds=self.metrics.uptime_seconds,
            components={
                "index": idx_st,
                "artifact_store": art_st,
                "session_memory": mem_st,
            },
            warnings=tuple(warnings),
        )

    def prometheus_metrics(self) -> str:
        self._update_memory_gauges()
        return self.metrics.to_prometheus()
