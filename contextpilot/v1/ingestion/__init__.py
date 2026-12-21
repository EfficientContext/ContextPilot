"""Ingestion layer: Stage 1 (MCP Protocol Shield) & Stage 2 (Pluggable Unitizer)."""

from .shield import MCPProtocolShield, ShieldResult, STATIC_SEARCH_TOOLS_SCHEMA, canonical_json
from .unitizer import (
    ContentKind,
    CsvSplitter,
    DocumentHeadingSplitter,
    JsonSplitter,
    MarkdownTableSplitter,
    PlainTextSplitter,
    PythonAstSplitter,
    SemanticUnit,
    StructuredUnitizer,
    UnitizationResult,
    UnitizerRegistry,
    fingerprint_text,
)

__all__ = [
    "MCPProtocolShield",
    "ShieldResult",
    "STATIC_SEARCH_TOOLS_SCHEMA",
    "canonical_json",
    "ContentKind",
    "SemanticUnit",
    "UnitizationResult",
    "UnitizerRegistry",
    "StructuredUnitizer",
    "JsonSplitter",
    "MarkdownTableSplitter",
    "CsvSplitter",
    "PythonAstSplitter",
    "DocumentHeadingSplitter",
    "PlainTextSplitter",
    "fingerprint_text",
]
