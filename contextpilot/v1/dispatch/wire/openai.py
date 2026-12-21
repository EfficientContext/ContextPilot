"""OpenAI Responses & OpenAI/DeepSeek Chat wire compilers."""

from __future__ import annotations

from typing import Any, Dict, List, Optional, Sequence, Tuple


def build_user_tail(
    reordered_docs: Sequence[str],
    original_docs: Sequence[str],
    query: str,
    include_relevance_hint: str,
) -> Tuple[str, bool]:
    """Build trailing user prompt, adding a compact ranking map only when needed."""
    was_reordered = list(reordered_docs) != list(original_docs)
    add_hint = (
        include_relevance_hint == "always"
        or (include_relevance_hint == "if_reordered" and was_reordered)
    )
    if add_hint and reordered_docs:
        pos = {doc: i + 1 for i, doc in enumerate(reordered_docs)}
        ranking = " > ".join(f"#{pos[doc]}" for doc in original_docs if doc in pos)
        return f"Relevance order (1-based): {ranking}\n\nQuestion: {query}", was_reordered
    return f"Question: {query}", was_reordered


class OpenAIResponsesCompiler:
    """Wire compiler for OpenAI ``/v1/responses`` (per-chunk ``developer`` items + cache key)."""

    @property
    def provider_name(self) -> str:
        return "openai_responses"

    def plan_bucket_breakpoints(
        self,
        bucket_fp_sequences: Sequence[Sequence[int]],
        *,
        max_breakpoints: int = 0,
    ) -> List[Tuple[int, ...]]:
        # OpenAI Responses uses automatic server-side prefix caching (no explicit breakpoints)
        return [() for _ in bucket_fp_sequences]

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
        items = [{"role": "developer", "content": d} for d in reordered_docs]
        items.append({"role": "user", "content": user_tail})
        payload: Dict[str, Any] = {"model": model_name, "input": items}
        if system_instruction:
            payload["instructions"] = system_instruction
        if cache_key:
            payload["prompt_cache_key"] = cache_key
        if tools:
            payload["tools"] = list(tools)
        return payload, was_reordered


class OpenAIChatCompiler:
    """Wire compiler for OpenAI/DeepSeek ``/v1/chat/completions`` (prefix-stable join)."""

    def __init__(self, provider: str = "openai_chat") -> None:
        self._provider = provider

    @property
    def provider_name(self) -> str:
        return self._provider

    def plan_bucket_breakpoints(
        self,
        bucket_fp_sequences: Sequence[Sequence[int]],
        *,
        max_breakpoints: int = 0,
    ) -> List[Tuple[int, ...]]:
        return [() for _ in bucket_fp_sequences]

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
        msgs: List[Dict[str, Any]] = []
        if system_instruction:
            msgs.append({"role": "system", "content": system_instruction})
        joined = ("\n\n".join(reordered_docs) + "\n\n" + user_tail) if reordered_docs else user_tail
        msgs.append({"role": "user", "content": joined})
        payload: Dict[str, Any] = {"model": model_name, "messages": msgs}
        if tools:
            payload["tools"] = list(tools)
        return payload, was_reordered
