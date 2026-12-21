"""Anthropic Messages API wire compiler + exact prefix-trie breakpoint planner."""

from __future__ import annotations

from collections import Counter
from typing import Any, Dict, List, Optional, Sequence, Tuple

from .openai import build_user_tail


class PrefixTrieBreakpointPlanner:
    """Selects up to ``max_breakpoints`` prefix-trie branch points per request.

    Avoids wasting Anthropic's +25% cache-write surcharge on unshared unique
    tail chunks while maximizing reuse across sibling queries in a worker bucket.
    """

    @staticmethod
    def plan(
        fp_sequences: Sequence[Sequence[int]],
        *,
        max_breakpoints: int = 3,
    ) -> List[Tuple[int, ...]]:
        if max_breakpoints <= 0:
            return [() for _ in fp_sequences]

        prefix_counts: Counter = Counter()
        for seq in fp_sequences:
            h: Tuple[int, ...] = ()
            for fp in seq:
                h = h + (fp,)
                prefix_counts[h] += 1

        results: List[Tuple[int, ...]] = []
        for seq in fp_sequences:
            deepest = -1
            branch_pts: List[int] = []
            prev_cnt: Optional[int] = None
            h = ()
            for idx, fp in enumerate(seq):
                h = h + (fp,)
                cnt = prefix_counts[h]
                if cnt >= 2:
                    deepest = idx
                    if prev_cnt is not None and cnt < prev_cnt and idx > 0:
                        branch_pts.append(idx - 1)
                    prev_cnt = cnt
                else:
                    break
            chosen: List[int] = []
            if deepest >= 0:
                cands = sorted(set(branch_pts + [deepest]))
                if len(cands) <= max_breakpoints:
                    chosen = cands
                elif max_breakpoints == 1:
                    chosen = [deepest]
                elif max_breakpoints == 2:
                    chosen = sorted({cands[0], deepest})
                else:
                    chosen = sorted({cands[0], cands[len(cands) // 2], deepest})
            results.append(tuple(chosen))
        return results


class AnthropicMessagesCompiler:
    """Wire compiler for Anthropic ``/v1/messages`` with prefix-trie ``cache_control``."""

    @property
    def provider_name(self) -> str:
        return "anthropic_messages"

    def plan_bucket_breakpoints(
        self,
        bucket_fp_sequences: Sequence[Sequence[int]],
        *,
        max_breakpoints: int = 3,
    ) -> List[Tuple[int, ...]]:
        return PrefixTrieBreakpointPlanner.plan(
            bucket_fp_sequences, max_breakpoints=max_breakpoints
        )

    def compile_request(
        self,
        *,
        reordered_docs: Sequence[str],
        original_docs: Sequence[str],
        query: str,
        model_name: str,
        system_instruction: Optional[str] = None,
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        cache_key: Optional[str] = None,
        cache_breakpoints: Sequence[int] = (),
        include_relevance_hint: str = "if_reordered",
    ) -> Tuple[Dict[str, Any], bool]:
        user_tail, was_reordered = build_user_tail(
            reordered_docs, original_docs, query, include_relevance_hint
        )
        bp_set = set(cache_breakpoints)
        blocks: List[Dict[str, Any]] = []
        for idx, doc in enumerate(reordered_docs):
            blk: Dict[str, Any] = {"type": "text", "text": doc}
            if idx in bp_set:
                blk["cache_control"] = {"type": "ephemeral"}
            blocks.append(blk)
        blocks.append({"type": "text", "text": user_tail})

        payload: Dict[str, Any] = {
            "model": model_name,
            "messages": [{"role": "user", "content": blocks}],
        }
        if system_instruction:
            payload["system"] = [
                {
                    "type": "text",
                    "text": system_instruction,
                    "cache_control": {"type": "ephemeral"},
                }
            ]
        if tools:
            payload["tools"] = list(tools)
        return payload, was_reordered
