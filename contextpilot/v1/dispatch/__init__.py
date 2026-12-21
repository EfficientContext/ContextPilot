"""Stage 5: Dispatch layer composing pluggable PartitionStrategy & WireCompiler registries."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.config import DispatchConfig, ModelPolicyProfile
from .partitioning import (
    ConsistentHashPartitionStrategy,
    ConsistentHashRing,
    LPTPartitionStrategy,
    PartitionStrategyRegistry,
)
from .wire import (
    AnthropicMessagesCompiler,
    OpenAIChatCompiler,
    OpenAIResponsesCompiler,
    PrefixTrieBreakpointPlanner,
    WireCompilerRegistry,
)


@dataclass(frozen=True)
class CompiledItem:
    original_index: int
    provider: str
    payload: Dict[str, Any]
    was_reordered: bool
    policy_bypassed: bool
    cache_breakpoints: Tuple[int, ...] = ()


@dataclass(frozen=True)
class WorkerBucket:
    worker_id: int
    prompt_cache_key: Optional[str]
    items: List[CompiledItem] = field(default_factory=list)
    subtree_roots: List[Optional[int]] = field(default_factory=list)


class SubtreeDispatcher:
    """Clean Stage-5 coordinator: delegates ALL partitioning & wire encoding to registries."""

    def __init__(
        self,
        config: Optional[DispatchConfig] = None,
        *,
        partition_registry: Optional[PartitionStrategyRegistry] = None,
        wire_registry: Optional[WireCompilerRegistry] = None,
    ) -> None:
        self.config = config or DispatchConfig()
        self.partition_registry = partition_registry or PartitionStrategyRegistry.default(
            vnodes_per_worker=self.config.vnodes_per_worker
        )
        self.wire_registry = wire_registry or WireCompilerRegistry.default()

    def assign_online_cache_key(
        self,
        root_fingerprint: Optional[int],
        *,
        base_cache_key: Optional[str] = None,
        partition_strategy: Optional[str] = None,
        num_workers: Optional[int] = None,
    ) -> Optional[str]:
        """Delegate online cache-key routing strictly to the configured PartitionStrategy."""
        bkey = base_cache_key if base_cache_key is not None else self.config.base_cache_key
        if not bkey or root_fingerprint is None:
            return bkey
        strategy = self.partition_registry.get(
            partition_strategy or self.config.partition_strategy
        )
        worker_id = strategy.assign_key(
            f"root:{root_fingerprint}",
            num_workers=num_workers or self.config.num_workers,
        )
        return f"{bkey}-w{worker_id}"

    def partition(
        self,
        subtrees: Sequence[Sequence[int]],
        root_fingerprints: Sequence[Optional[int]],
        *,
        num_workers: Optional[int] = None,
        partition_strategy: Optional[str] = None,
        base_cache_key: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        strategy = self.partition_registry.get(
            partition_strategy or self.config.partition_strategy
        )
        return strategy.assign_subtrees(
            subtrees,
            root_fingerprints,
            num_workers=num_workers or self.config.num_workers,
            base_cache_key=(
                base_cache_key if base_cache_key is not None else self.config.base_cache_key
            ),
        )

    def compile_single(
        self,
        *,
        reordered_docs: Sequence[str],
        original_docs: Sequence[str],
        query: str,
        profile: ModelPolicyProfile,
        system_instruction: Optional[str] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        cache_key: Optional[str] = None,
        cache_breakpoints: Sequence[int] = (),
        include_relevance_hint: Optional[str] = None,
    ) -> Tuple[Dict[str, Any], bool]:
        compiler = self.wire_registry.get(profile.provider)
        return compiler.compile_request(
            reordered_docs=reordered_docs,
            original_docs=original_docs,
            query=query,
            model_name=profile.name,
            system_instruction=system_instruction,
            tools=tools,
            cache_key=cache_key,
            cache_breakpoints=cache_breakpoints,
            include_relevance_hint=include_relevance_hint or self.config.include_relevance_hint,
        )

    def compile_buckets(
        self,
        *,
        raw_buckets: Sequence[Dict[str, Any]],
        all_original_docs: Sequence[Sequence[str]],
        all_reordered_docs: Sequence[Sequence[str]],
        all_reordered_fps: Sequence[Sequence[int]],
        all_queries: Sequence[str],
        profile: ModelPolicyProfile,
        system_instruction: Optional[str] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        policy_bypassed: bool = False,
    ) -> List[WorkerBucket]:
        compiler = self.wire_registry.get(profile.provider)
        out: List[WorkerBucket] = []
        for rb in raw_buckets:
            idxs: List[int] = rb["indices"]
            bucket_fps = [all_reordered_fps[i] for i in idxs]
            if policy_bypassed:
                bp_list = [() for _ in idxs]
            else:
                bp_list = compiler.plan_bucket_breakpoints(
                    bucket_fps, max_breakpoints=profile.max_cache_breakpoints
                )

            compiled_items: List[CompiledItem] = []
            for orig_i, bps in zip(idxs, bp_list):
                payload, was_reordered = compiler.compile_request(
                    reordered_docs=all_reordered_docs[orig_i],
                    original_docs=all_original_docs[orig_i],
                    query=all_queries[orig_i],
                    model_name=profile.name,
                    system_instruction=system_instruction,
                    tools=tools,
                    cache_key=rb["prompt_cache_key"],
                    cache_breakpoints=bps,
                    include_relevance_hint=self.config.include_relevance_hint,
                )
                compiled_items.append(
                    CompiledItem(
                        original_index=orig_i,
                        provider=profile.provider,
                        payload=payload,
                        was_reordered=was_reordered,
                        policy_bypassed=policy_bypassed,
                        cache_breakpoints=bps,
                    )
                )
            out.append(
                WorkerBucket(
                    worker_id=rb["worker_id"],
                    prompt_cache_key=rb["prompt_cache_key"],
                    items=compiled_items,
                    subtree_roots=list(rb["subtree_roots"]),
                )
            )
        return out


__all__ = [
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
]
