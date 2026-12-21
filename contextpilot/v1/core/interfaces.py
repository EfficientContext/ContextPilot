"""Explicit architectural ports (Protocols) for ContextPilot 1.0.

Every stage in the 5-stage pipeline depends on these narrow structural
interfaces rather than concrete implementations, enabling:
  - Clean Dependency Injection in :class:`ContextPilotEngine`
  - Open/Closed extension (custom wire compilers, splitters, partitioners,
    or external Redis/Postgres backends) without editing core engine code.
"""

from __future__ import annotations

from typing import Any, Dict, Iterable, List, Optional, Protocol, Sequence, Tuple, Union, runtime_checkable


@runtime_checkable
class ContentSplitter(Protocol):
    """Pluggable format-specific splitter registered in :class:`UnitizerRegistry`."""

    @property
    def kind_name(self) -> str: ...

    def can_handle(self, text: str, source_uri: str = "") -> bool: ...

    def split(self, text: str, max_chars: int) -> List[Tuple[str, str]]:
        """Return list of ``(header_prefix, unit_text)`` pairs."""
        ...


@runtime_checkable
class PartitionStrategy(Protocol):
    """Pluggable strategy assigning whole prefix subtrees to worker buckets."""

    @property
    def strategy_name(self) -> str: ...

    def assign_subtrees(
        self,
        subtrees: Sequence[Sequence[int]],
        root_fingerprints: Sequence[Optional[int]],
        *,
        num_workers: int,
        base_cache_key: Optional[str] = None,
    ) -> List[Dict[str, Any]]: ...


@runtime_checkable
class WireCompiler(Protocol):
    """Pluggable provider wire-protocol compiler (zero if/elif provider switches)."""

    @property
    def provider_name(self) -> str: ...

    def plan_bucket_breakpoints(
        self,
        bucket_fp_sequences: Sequence[Sequence[int]],
        *,
        max_breakpoints: int = 0,
    ) -> List[Tuple[int, ...]]: ...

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
    ) -> Tuple[Dict[str, Any], bool]: ...


@runtime_checkable
class ArtifactStorePort(Protocol):
    """Storage port for versioned externalized artifacts."""

    def put(
        self,
        *,
        session_id: str,
        content: str,
        resource_uri: str = "",
        content_kind: str = "plain",
        metadata: Optional[Dict[str, Any]] = None,
        now: Optional[float] = None,
    ) -> Any: ...

    def invalidate_resource(self, session_id: str, resource_uri: str) -> int: ...

    def read_slice(
        self,
        artifact_id: str,
        start_line: int = 1,
        end_line: int = 100,
        *,
        now: Optional[float] = None,
    ) -> Any: ...

    def read_json_path(
        self,
        artifact_id: str,
        path: str,
        *,
        now: Optional[float] = None,
    ) -> Any: ...

    def compact(self, *, now: Optional[float] = None, purge_stale: bool = False) -> Dict[str, int]: ...

    def stats(self) -> Dict[str, Any]: ...

    def close(self) -> None: ...


@runtime_checkable
class PrefixIndexPort(Protocol):
    """Index port for bounded fingerprint prefix matching and batch DFS scheduling."""

    @staticmethod
    def fingerprint_str(text: str) -> int: ...

    def search_and_insert(
        self,
        fingerprints: Sequence[int],
        *,
        group_ids: Optional[Sequence[Any]] = None,
        token_lens: Optional[Sequence[int]] = None,
        now: Optional[float] = None,
    ) -> Any: ...

    def reorder_and_schedule_batch(
        self,
        batch_fingerprints: Sequence[Sequence[int]],
        *,
        batch_group_ids: Optional[Sequence[Optional[Sequence[Any]]]] = None,
        batch_token_lens: Optional[Sequence[Optional[Sequence[int]]]] = None,
        record_in_live_index: bool = False,
        now: Optional[float] = None,
    ) -> Any: ...

    def stats(self) -> Dict[str, Any]: ...
