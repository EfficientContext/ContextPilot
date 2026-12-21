"""Ingestion layer: Stage 1 (MCP Protocol Shield) & Stage 2 (Pluggable Unitizer)."""

from .shield import MCPProtocolShield, ShieldResult, STATIC_SEARCH_TOOLS_SCHEMA, canonical_json
from .unitizer import (
    DEFAULT_BOUNDARY_SEPARATORS,
    ContentKind,
    CsvSplitter,
    DocumentHeadingSplitter,
    JsonSplitter,
    MarkdownTableSplitter,
    PassthroughSplitter,
    PlainTextSplitter,
    PythonAstSplitter,
    SemanticUnit,
    StructuredUnitizer,
    UnitizationResult,
    UnitizerRegistry,
    fingerprint_text,
    recursive_boundary_spans,
    recursive_boundary_split,
)

__all__ = [
    "MCPProtocolShield",
    "ShieldResult",
    "STATIC_SEARCH_TOOLS_SCHEMA",
    "canonical_json",
    "ContentKind",
    "DEFAULT_BOUNDARY_SEPARATORS",
    "SemanticUnit",
    "UnitizationResult",
    "UnitizerRegistry",
    "StructuredUnitizer",
    "JsonSplitter",
    "MarkdownTableSplitter",
    "CsvSplitter",
    "PythonAstSplitter",
    "DocumentHeadingSplitter",
    "PassthroughSplitter",
    "PlainTextSplitter",
    "fingerprint_text",
    "recursive_boundary_spans",
    "recursive_boundary_split",
]
