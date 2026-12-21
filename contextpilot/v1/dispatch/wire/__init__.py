"""Pluggable provider wire-compiler registry (Open/Closed Principle, zero if/elif)."""

from __future__ import annotations

from typing import Dict, Iterable, List

from ...core.interfaces import WireCompiler
from .anthropic import AnthropicMessagesCompiler, PrefixTrieBreakpointPlanner
from .openai import OpenAIChatCompiler, OpenAIResponsesCompiler, build_user_tail


class WireCompilerRegistry:
    """Maps provider names to pluggable :class:`WireCompiler` adapters."""

    def __init__(self) -> None:
        self._compilers: Dict[str, WireCompiler] = {}

    def register(
        self, compiler: WireCompiler, *, aliases: Iterable[str] = ()
    ) -> None:
        self._compilers[compiler.provider_name] = compiler
        for alias in aliases:
            self._compilers[alias] = compiler

    def get(self, provider_name: str) -> WireCompiler:
        found = self._compilers.get(provider_name)
        if found is None:
            raise KeyError(
                f"No WireCompiler registered for provider {provider_name!r}; "
                f"registered={sorted(self._compilers)}"
            )
        return found

    def providers(self) -> List[str]:
        return sorted(self._compilers.keys())

    @classmethod
    def default(cls) -> "WireCompilerRegistry":
        reg = cls()
        reg.register(OpenAIResponsesCompiler())
        reg.register(AnthropicMessagesCompiler())
        reg.register(OpenAIChatCompiler("openai_chat"), aliases=("deepseek_chat",))
        return reg


__all__ = [
    "WireCompilerRegistry",
    "OpenAIResponsesCompiler",
    "OpenAIChatCompiler",
    "AnthropicMessagesCompiler",
    "PrefixTrieBreakpointPlanner",
    "build_user_tail",
]
