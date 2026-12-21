"""Stage 1: MCP Protocol Prefix Shield (canonical encoding & prefix stabilization)."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence, Tuple

from ..core.config import ShieldConfig

_ISO_TS_RE = re.compile(
    r"\b\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:\.\d+)?(?:Z|[+-]\d{2}:?\d{2})?\b"
)
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)

STATIC_SEARCH_TOOLS_SCHEMA: Dict[str, Any] = {
    "type": "function",
    "function": {
        "name": "search_tools",
        "description": (
            "Search available on-demand MCP/extension tools by keyword and load "
            "their schemas into the trailing turn without disturbing the cached prefix."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "query": {
                    "type": "string",
                    "description": "Capability or tool name keyword.",
                },
                "limit": {
                    "type": "integer",
                    "minimum": 1,
                    "maximum": 20,
                    "default": 5,
                },
            },
            "required": ["query"],
            "additionalProperties": False,
        },
    },
}


def canonical_json(obj: Any) -> str:
    """Deterministic JSON encoding (sorted keys, compact separators, UTF-8)."""
    return json.dumps(obj, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def _deep_canonicalize(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {k: _deep_canonicalize(obj[k]) for k in sorted(obj.keys())}
    if isinstance(obj, list):
        return [_deep_canonicalize(v) for v in obj]
    return obj


def _extract_tool_name(tool: Dict[str, Any]) -> str:
    if not isinstance(tool, dict):
        return ""
    fn = tool.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("name"), str):
        return fn["name"]
    name = tool.get("name")
    if isinstance(name, str):
        return name
    return canonical_json(tool)[:32]


def _extract_tool_description(tool: Dict[str, Any]) -> str:
    fn = tool.get("function")
    if isinstance(fn, dict) and isinstance(fn.get("description"), str):
        return fn["description"]
    desc = tool.get("description")
    return desc if isinstance(desc, str) else ""


@dataclass(frozen=True)
class ShieldResult:
    canonical_system: str
    frozen_core_tools: List[Dict[str, Any]]
    cold_tool_catalog: Dict[str, Dict[str, Any]]
    prefix_fingerprint: str
    stripped_volatile_fields: Dict[str, Any] = field(default_factory=dict)
    scrubbed_inline_tokens: int = 0

    @property
    def cold_tool_count(self) -> int:
        return len(self.cold_tool_catalog)


class MCPProtocolShield:
    """Stabilizes system prompts, MCP tool declarations, and metadata prefixes."""

    def __init__(self, config: Optional[ShieldConfig] = None) -> None:
        self.config = config or ShieldConfig()
        self._volatile_key_set = {k.lower() for k in self.config.strip_volatile_keys}

    def scrub_metadata(
        self, metadata: Optional[Dict[str, Any]]
    ) -> Tuple[Dict[str, Any], Dict[str, Any]]:
        if not metadata:
            return {}, {}
        stable: Dict[str, Any] = {}
        stripped: Dict[str, Any] = {}
        for k in sorted(metadata.keys()):
            v = metadata[k]
            if k.lower() in self._volatile_key_set:
                stripped[k] = v
            elif isinstance(v, dict):
                sub_s, sub_v = self.scrub_metadata(v)
                if sub_s:
                    stable[k] = sub_s
                if sub_v:
                    stripped[k] = sub_v
            else:
                stable[k] = _deep_canonicalize(v)
        return stable, stripped

    def scrub_system_prompt(self, system_prompt: str) -> Tuple[str, int]:
        text = system_prompt.replace("\r\n", "\n").strip()
        replaced = 0
        if self.config.scrub_inline_timestamps:
            text, n_ts = _ISO_TS_RE.subn("<TIMESTAMP_REDACTED>", text)
            replaced += n_ts
        if self.config.scrub_inline_uuids:
            text, n_uid = _UUID_RE.subn("<UUID_REDACTED>", text)
            replaced += n_uid
        return text, replaced

    def shield_tools(
        self, tools: Optional[Sequence[Dict[str, Any]]]
    ) -> Tuple[List[Dict[str, Any]], Dict[str, Dict[str, Any]]]:
        if not tools:
            return [], {}

        by_name: Dict[str, Dict[str, Any]] = {}
        for tool in tools:
            name = _extract_tool_name(tool)
            by_name[name] = _deep_canonicalize(tool)

        core_set = set(self.config.core_tool_names)
        sorted_names = sorted(by_name.keys())

        core_tools: List[Dict[str, Any]] = []
        cold_catalog: Dict[str, Dict[str, Any]] = {}

        if core_set:
            for name in sorted_names:
                if name in core_set:
                    core_tools.append(by_name[name])
                else:
                    cold_catalog[name] = by_name[name]
        else:
            limit = self.config.max_inline_tools
            for idx, name in enumerate(sorted_names):
                if idx < limit:
                    core_tools.append(by_name[name])
                else:
                    cold_catalog[name] = by_name[name]

        if cold_catalog and self.config.inject_search_tool_for_cold:
            if "search_tools" not in {_extract_tool_name(t) for t in core_tools}:
                core_tools.append(_deep_canonicalize(STATIC_SEARCH_TOOLS_SCHEMA))
                core_tools.sort(key=_extract_tool_name)

        return core_tools, cold_catalog

    def resolve_cold_tools(
        self,
        cold_catalog: Dict[str, Dict[str, Any]],
        query: str,
        limit: int = 5,
    ) -> List[Dict[str, Any]]:
        if not cold_catalog or not query.strip():
            return []
        terms = [t for t in re.findall(r"[a-z0-9_]+", query.lower()) if t]
        scored: List[Tuple[int, str, Dict[str, Any]]] = []
        for name, schema in cold_catalog.items():
            haystack = f"{name} {_extract_tool_description(schema)}".lower()
            score = sum(3 if t in name.lower() else (1 if t in haystack else 0) for t in terms)
            if score > 0:
                scored.append((score, name, schema))
        scored.sort(key=lambda x: (-x[0], x[1]))
        return [item[2] for item in scored[: max(1, limit)]]

    def shield_request(
        self,
        *,
        system_prompt: str = "",
        tools: Optional[Sequence[Dict[str, Any]]] = None,
        prefix_metadata: Optional[Dict[str, Any]] = None,
    ) -> ShieldResult:
        clean_system, n_scrubbed = self.scrub_system_prompt(system_prompt)
        stable_meta, stripped_meta = self.scrub_metadata(prefix_metadata)
        core_tools, cold_catalog = self.shield_tools(tools)

        if stable_meta:
            canonical_system = (
                f"{clean_system}\n\n[PREFIX_METADATA]{canonical_json(stable_meta)}"
                if clean_system
                else f"[PREFIX_METADATA]{canonical_json(stable_meta)}"
            )
        else:
            canonical_system = clean_system

        h = hashlib.blake2b(digest_size=16)
        h.update(canonical_system.encode("utf-8"))
        h.update(b"\x00")
        h.update(canonical_json(core_tools).encode("utf-8"))

        return ShieldResult(
            canonical_system=canonical_system,
            frozen_core_tools=core_tools,
            cold_tool_catalog=cold_catalog,
            prefix_fingerprint=h.hexdigest(),
            stripped_volatile_fields=stripped_meta,
            scrubbed_inline_tokens=n_scrubbed,
        )
