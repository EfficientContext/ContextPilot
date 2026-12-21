"""
Convenience functions for common ContextPilot workflows.

These functions provide a minimal-code interface so users can add
ContextPilot to an existing program with just two lines:

    import contextpilot as cp          # line 1
    messages = cp.optimize(docs, query) # line 2
"""

from typing import List, Optional, Tuple, Dict, Any
import re

_CLOUD_ORDINAL_ANCHOR_RE = re.compile(r"^\s*(?:\[#?\d+\]|#\d+\b)")

# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

_default_pilot = None


def _get_pilot():
    """Return (or lazily create) the module-level ContextPilot instance."""
    global _default_pilot
    if _default_pilot is None:
        from .server.live_index import ContextPilot
        _default_pilot = ContextPilot(use_gpu=False)
    return _default_pilot


# ---------------------------------------------------------------------------
# Prompt helpers (internal)
# ---------------------------------------------------------------------------

def build_cloud_messages(
    reordered_docs: List[str],
    original_docs: List[str],
    query: str,
    *,
    system_instruction: Optional[str] = None,
    cloud_format: str = "openai_responses",
    include_relevance_hint: str = "if_reordered",
) -> List[Dict[str, Any]]:
    """Build cloud-cache-friendly segmented messages.

    Places each document in its own discrete message/block so commercial cloud
    APIs can match prefixes on chunk boundaries, and places dynamic content
    (conditional relevance mapping + user query) strictly in the trailing
    ``user`` message so the shared prefix stays immutable.

    Args:
        reordered_docs: Reordered document texts.
        original_docs: Original retriever-ordered document texts.
        query: User question string.
        system_instruction: Optional static system instruction (included as
            leading system message when ``cloud_format == "openai_segmented"``;
            for ``"openai_responses"``, pass ``instructions=system_instruction``
            at the top-level request parameter).
        cloud_format: ``"openai_responses"`` (per-chunk ``developer`` items),
            ``"openai_segmented"`` (optional ``system`` + per-chunk ``developer``),
            or ``"anthropic"`` (single user message with per-chunk text blocks
            and ephemeral cache_control breakpoint on the final document block).
        include_relevance_hint: ``"if_reordered"`` (default — zero token overhead
            when order is unchanged), ``"always"``, or ``"never"``.
    """
    was_reordered = list(reordered_docs) != list(original_docs)
    if cloud_format in ("openai_chat", "deepseek_chat"):
        rendered_docs = list(reordered_docs)
        has_anchors = bool(rendered_docs) and all(
            _CLOUD_ORDINAL_ANCHOR_RE.match(d) is not None for d in rendered_docs
        )
        if include_relevance_hint == "always" and rendered_docs:
            if not has_anchors:
                rendered_docs = [f"[#{i + 1}]\n{d}" for i, d in enumerate(rendered_docs)]
            pos = {doc: i + 1 for i, doc in enumerate(reordered_docs)}
            ranking = " > ".join(f"#{pos[doc]}" for doc in original_docs if doc in pos)
            user_content = f"Relevance order (1-based): {ranking}\n\nQuestion: {query}"
        elif include_relevance_hint == "if_reordered" and was_reordered and has_anchors:
            pos = {doc: i + 1 for i, doc in enumerate(reordered_docs)}
            ranking = " > ".join(f"#{pos[doc]}" for doc in original_docs if doc in pos)
            user_content = f"Relevance order (1-based): {ranking}\n\nQuestion: {query}"
        else:
            user_content = f"Question: {query}"
        messages: List[Dict[str, Any]] = []
        if system_instruction:
            messages.append({"role": "system", "content": system_instruction})
        joined = ("\n\n".join(rendered_docs) + "\n\n" + user_content) if rendered_docs else user_content
        messages.append({"role": "user", "content": joined})
        return messages

    add_hint = (
        include_relevance_hint == "always"
        or (include_relevance_hint == "if_reordered" and was_reordered)
    )
    if add_hint and reordered_docs:
        pos = {doc: i + 1 for i, doc in enumerate(reordered_docs)}
        ranking = " > ".join(f"#{pos[doc]}" for doc in original_docs if doc in pos)
        user_content = f"Relevance order (1-based): {ranking}\n\nQuestion: {query}"
    else:
        user_content = f"Question: {query}"

    if cloud_format == "anthropic":
        blocks: List[Dict[str, Any]] = []
        for idx, doc in enumerate(reordered_docs):
            blk: Dict[str, Any] = {"type": "text", "text": doc}
            if idx == len(reordered_docs) - 1:
                blk["cache_control"] = {"type": "ephemeral"}
            blocks.append(blk)
        blocks.append({"type": "text", "text": user_content})
        return [{"role": "user", "content": blocks}]

    messages: List[Dict[str, Any]] = []
    if system_instruction and cloud_format == "openai_segmented":
        messages.append({"role": "system", "content": system_instruction})
    for doc in reordered_docs:
        messages.append({"role": "developer", "content": doc})
    messages.append({"role": "user", "content": user_content})
    return messages


def _build_system_prompt(
    reordered_docs: List[str],
    original_docs: List[str],
    system_instruction: Optional[str] = None,
) -> str:
    """Build a system prompt with reordered documents and importance ranking."""
    docs_section = "\n".join(
        f"[{i + 1}] {doc}" for i, doc in enumerate(reordered_docs)
    )

    # Importance ranking: maps each doc back to its position in the
    # reordered list, then lists those positions in the *original* order
    # so the model still prioritises by relevance.
    pos = {doc: i + 1 for i, doc in enumerate(reordered_docs)}
    importance_ranking = " > ".join(
        str(pos[doc]) for doc in original_docs if doc in pos
    )

    parts = []
    if system_instruction:
        parts.append(system_instruction)
    parts.append(
        f"Answer the question based on the provided documents.\n\n"
        f"<documents>\n{docs_section}\n</documents>\n\n"
        f"Read the documents in this importance ranking: {importance_ranking}\n"
        f"Prioritize information from higher-ranked documents."
    )
    return "\n\n".join(parts)


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def optimize(
    docs: List[str],
    query: str,
    *,
    conversation_id: Optional[str] = None,
    system_instruction: Optional[str] = None,
    cloud_format: Optional[str] = None,
    group_of: Optional[Dict[str, Any]] = None,
    include_relevance_hint: str = "if_reordered",
    token_lens: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Optimize context ordering and return ready-to-use LLM messages."""
    pilot = _get_pilot()
    return pilot.optimize(
        docs,
        query,
        conversation_id=conversation_id,
        system_instruction=system_instruction,
        cloud_format=cloud_format,
        group_of=group_of,
        include_relevance_hint=include_relevance_hint,
        token_lens=token_lens,
    )


def optimize_batch(
    all_docs: List[List[str]],
    all_queries: List[str],
    *,
    system_instruction: Optional[str] = None,
    cloud_format: Optional[str] = None,
    group_of: Optional[Dict[str, Any]] = None,
    include_relevance_hint: str = "if_reordered",
    token_lens: Optional[Dict[str, int]] = None,
) -> Tuple[List[List[Dict[str, Any]]], List[int]]:
    """Batch-optimize contexts and return messages in DFS pre-order schedule."""
    if len(all_docs) != len(all_queries):
        raise ValueError(
            f"all_docs ({len(all_docs)}) and all_queries "
            f"({len(all_queries)}) must have the same length."
        )

    from .server.live_index import ContextPilot
    pilot = ContextPilot(use_gpu=False)
    return pilot.optimize_batch(
        all_docs,
        all_queries,
        system_instruction=system_instruction,
        cloud_format=cloud_format,
        group_of=group_of,
        include_relevance_hint=include_relevance_hint,
        token_lens=token_lens,
    )


def optimize_batch_partitioned(
    all_docs: List[List[str]],
    all_queries: List[str],
    *,
    num_workers: int = 4,
    base_cache_key: Optional[str] = None,
    system_instruction: Optional[str] = None,
    cloud_format: str = "openai_responses",
    group_of: Optional[Dict[str, Any]] = None,
    include_relevance_hint: str = "if_reordered",
    token_lens: Optional[Dict[str, int]] = None,
) -> List[Dict[str, Any]]:
    """Batch-optimize contexts and partition whole root subtrees across workers.

    Combines hierarchical prefix clustering + prefix-trie DFS pre-order +
    LPT subtree-partitioned concurrency (inter-subtree parallel, intra-subtree
    serial) with per-worker ``prompt_cache_key`` isolation.

    Returns:
        List of worker bucket dicts, each containing:
        - ``worker_id``: int
        - ``prompt_cache_key``: Optional[str]
        - ``items``: List of ``{"original_index": int, "messages": list}`` in
          strict serial execution order for that worker.
    """
    if len(all_docs) != len(all_queries):
        raise ValueError(
            f"all_docs ({len(all_docs)}) and all_queries "
            f"({len(all_queries)}) must have the same length."
        )

    from .context_ordering.inter_scheduler import (
        InterContextScheduler,
        partition_subtrees_for_workers,
    )
    from .server.live_index import ContextPilot

    pilot = ContextPilot(use_gpu=False)
    reordered_contexts, order = pilot.reorder(
        all_docs, group_of=group_of, token_lens=token_lens
    )
    # Build exact prefix trie over reordered_contexts (already indexed in scheduled order)
    _, subtrees = InterContextScheduler._build_prefix_trie_dfs(reordered_contexts)
    raw_buckets = partition_subtrees_for_workers(
        subtrees, num_workers=num_workers, base_cache_key=base_cache_key
    )

    out_buckets: List[Dict[str, Any]] = []
    for rb in raw_buckets:
        items = []
        for sched_pos in rb["indices"]:
            orig_idx = order[sched_pos]
            msgs = build_cloud_messages(
                reordered_contexts[sched_pos],
                all_docs[orig_idx],
                all_queries[orig_idx],
                system_instruction=system_instruction,
                cloud_format=cloud_format,
                include_relevance_hint=include_relevance_hint,
            )
            items.append({"original_index": orig_idx, "messages": msgs})
        out_buckets.append({
            "worker_id": rb["worker_id"],
            "prompt_cache_key": rb["prompt_cache_key"],
            "items": items,
        })
    return out_buckets
