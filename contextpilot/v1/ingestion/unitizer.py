"""Stage 2: Pluggable Type-Aware Structured Unitizer.

Every content format is an independent :class:`ContentSplitter` registered in
:class:`UnitizerRegistry` (zero hardcoded ``if kind == ...`` chains). Callers
can register domain splitters (SQL, Protobuf, PDF-clause, XML) without touching
existing code.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import io
import json
import re
from dataclasses import dataclass
from enum import Enum
from typing import Dict, List, Optional, Tuple, Union

from ..core.config import UnitizerConfig
from ..core.interfaces import ContentSplitter


class ContentKind(str, Enum):
    JSON = "json"
    MARKDOWN_TABLE = "markdown_table"
    CSV = "csv"
    CODE_PYTHON = "code_python"
    DOCUMENT = "document"
    PASSTHROUGH = "passthrough"
    PLAIN = "plain"


_MD_TABLE_SEP_RE = re.compile(r"^\s*\|?(?:\s*:?-{3,}:?\s*\|)+\s*:?-{3,}:?\s*\|?\s*$")
# Pure structural markup headings only (Markdown ATX + generic numbered outlines);
# domain-specific heading/clause rules belong in external ContentSplitter plugins.
_DOC_HEADING_RE = re.compile(
    r"^(?:#{1,6}\s+\S.*|\d{1,3}(?:\.\d{1,3})*\.\s+\S.{0,75})$"
)

# Universal, domain- and language-agnostic boundary hierarchy (coarsest -> finest).
DEFAULT_BOUNDARY_SEPARATORS: Tuple[str, ...] = (
    "\n\n",
    "\n",
    "。",
    "！",
    "？",
    "；",
    ". ",
    "! ",
    "? ",
    "; ",
    "：",
    ": ",
    "，",
    ", ",
    " ",
)


def recursive_boundary_spans(
    text: str,
    max_chars: int,
    *,
    min_ratio: float = 0.55,
    separators: Tuple[str, ...] = DEFAULT_BOUNDARY_SEPARATORS,
) -> List[Tuple[int, int]]:
    """Compute exact ``(start, end)`` spans using pure recursive delimiter fallback.

    Tries coarser structural separators first within ``[pos + max_chars * min_ratio,
    pos + max_chars]``. Never splits mid-word whenever any whitespace exists in the
    window; contains zero domain keywords or language-specific abbreviation tables.
    """
    n = len(text)
    if n == 0:
        return []
    if max_chars <= 0 or n <= max_chars:
        return [(0, n)]

    spans: List[Tuple[int, int]] = []
    pos = 0
    while pos < n:
        limit = min(n, pos + max_chars)
        if limit == n:
            end = n
        else:
            min_cut = pos + int(max_chars * min_ratio)
            end = -1
            for sep in separators:
                idx = text.rfind(sep, min_cut, limit)
                if idx != -1:
                    end = idx + len(sep)
                    break
            if end == -1:
                # Wider word-boundary fallback so long unbroken sentences still avoid mid-word cuts
                sp = text.rfind(" ", pos + 1, limit)
                end = (sp + 1) if sp > pos else limit
            # Consume contiguous horizontal spaces after a space-terminated cut so the
            # next chunk never starts with stray indentation/padding.
            while end < n and end > pos and text[end - 1] == " " and text[end] == " ":
                end += 1
        spans.append((pos, end))
        pos = end
    return spans


def recursive_boundary_split(
    text: str,
    max_chars: int,
    *,
    min_ratio: float = 0.55,
    separators: Tuple[str, ...] = DEFAULT_BOUNDARY_SEPARATORS,
) -> List[str]:
    """Split oversized prose on universal delimiter boundaries (never mid-word)."""
    if len(text) <= max_chars:
        return [text]
    out: List[str] = []
    for start, end in recursive_boundary_spans(
        text, max_chars, min_ratio=min_ratio, separators=separators
    ):
        seg = text[start:end].strip()
        if seg:
            out.append(seg)
    return out or [text]


def fingerprint_text(text: str) -> Tuple[int, str]:
    digest = hashlib.blake2b(text.encode("utf-8", errors="replace"), digest_size=16).digest()
    return int.from_bytes(digest[:8], "big", signed=False), digest.hex()


def _pack_segments(segments: List[str], max_chars: int, joiner: str) -> List[Tuple[str, str]]:
    chunks: List[Tuple[str, str]] = []
    buf: List[str] = []
    buf_len = 0
    for seg in segments:
        if not seg:
            continue
        if buf and buf_len + len(seg) + len(joiner) > max_chars:
            chunks.append(("", joiner.join(buf).strip()))
            buf = []
            buf_len = 0
        buf.append(seg)
        buf_len += len(seg) + len(joiner)
    if buf:
        chunks.append(("", joiner.join(buf).strip()))
    return chunks


# ---------------------------------------------------------------------------
# Concrete pluggable ContentSplitter implementations
# ---------------------------------------------------------------------------


class PlainTextSplitter:
    def __init__(
        self,
        *,
        min_ratio: float = 0.55,
        separators: Tuple[str, ...] = DEFAULT_BOUNDARY_SEPARATORS,
    ) -> None:
        self.min_ratio = min_ratio
        self.separators = separators

    @property
    def kind_name(self) -> str:
        return ContentKind.PLAIN.value

    def can_handle(self, text: str, source_uri: str = "") -> bool:
        return True  # fallback

    def split(self, text: str, max_chars: int) -> List[Tuple[str, str]]:
        if len(text) <= max_chars:
            return [("", text)]
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
        expanded: List[str] = []
        for p in paras:
            if len(p) <= max_chars:
                expanded.append(p)
            else:
                expanded.extend(
                    recursive_boundary_split(
                        p,
                        max_chars,
                        min_ratio=self.min_ratio,
                        separators=self.separators,
                    )
                )
        if len(expanded) <= 1:
            return [("", text)]
        return _pack_segments(expanded, max_chars, joiner="\n\n")


class PassthroughSplitter:
    """Zero-chunking pass-through for pre-chunked upstream units or whole-doc prefixes.

    Never hijacks auto-detection (``can_handle`` returns ``False``); opt in via
    ``unitize(..., content_kind=ContentKind.PASSTHROUGH)`` or by using it as a
    registry fallback.
    """

    @property
    def kind_name(self) -> str:
        return ContentKind.PASSTHROUGH.value

    def can_handle(self, text: str, source_uri: str = "") -> bool:
        return False

    def split(self, text: str, max_chars: int) -> List[Tuple[str, str]]:
        return [("", text)]


class JsonSplitter:
    @property
    def kind_name(self) -> str:
        return ContentKind.JSON.value

    def can_handle(self, text: str, source_uri: str = "") -> bool:
        s = text.strip()
        if not (
            source_uri.lower().endswith(".json")
            or (s.startswith("{") and s.endswith("}"))
            or (s.startswith("[") and s.endswith("]"))
        ):
            return False
        try:
            return isinstance(json.loads(s), (dict, list))
        except (ValueError, TypeError):
            return False

    def split(self, text: str, max_chars: int) -> List[Tuple[str, str]]:
        try:
            parsed = json.loads(text)
        except (ValueError, TypeError):
            return PlainTextSplitter().split(text, max_chars)

        compact = json.dumps(parsed, sort_keys=True, ensure_ascii=False)
        if len(compact) <= max_chars:
            return [("", compact)]

        chunks: List[Tuple[str, str]] = []
        if isinstance(parsed, list):
            buf: List[object] = []
            buf_len = 2
            for item in parsed:
                item_s = json.dumps(item, sort_keys=True, ensure_ascii=False)
                if buf and buf_len + len(item_s) + 2 > max_chars:
                    chunks.append(("", json.dumps(buf, sort_keys=True, ensure_ascii=False)))
                    buf, buf_len = [], 2
                buf.append(item)
                buf_len += len(item_s) + 2
            if buf:
                chunks.append(("", json.dumps(buf, sort_keys=True, ensure_ascii=False)))
            return chunks

        if isinstance(parsed, dict):
            buf_d: dict = {}
            buf_len = 2
            for k in sorted(parsed.keys()):
                entry_s = json.dumps({k: parsed[k]}, sort_keys=True, ensure_ascii=False)
                if buf_d and buf_len + len(entry_s) > max_chars:
                    chunks.append(("", json.dumps(buf_d, sort_keys=True, ensure_ascii=False)))
                    buf_d, buf_len = {}, 2
                buf_d[k] = parsed[k]
                buf_len += len(entry_s)
            if buf_d:
                chunks.append(("", json.dumps(buf_d, sort_keys=True, ensure_ascii=False)))
            return chunks
        return [("", compact)]


class MarkdownTableSplitter:
    def __init__(self, bind_headers: bool = True) -> None:
        self.bind_headers = bind_headers

    @property
    def kind_name(self) -> str:
        return ContentKind.MARKDOWN_TABLE.value

    def can_handle(self, text: str, source_uri: str = "") -> bool:
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        return len(lines) >= 2 and "|" in lines[0] and bool(_MD_TABLE_SEP_RE.match(lines[1]))

    def split(self, text: str, max_chars: int) -> List[Tuple[str, str]]:
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        if len(lines) < 3 or not _MD_TABLE_SEP_RE.match(lines[1]):
            return PlainTextSplitter().split(text, max_chars)

        header = f"{lines[0]}\n{lines[1]}" if self.bind_headers else ""
        if len(text) <= max_chars:
            return [(header, "\n".join(lines))]

        chunks: List[Tuple[str, str]] = []
        cur: List[str] = []
        cur_len = len(header) + 1
        for row in lines[2:]:
            if cur and cur_len + len(row) + 1 > max_chars:
                body = f"{header}\n" + "\n".join(cur) if header else "\n".join(cur)
                chunks.append((header, body))
                cur, cur_len = [], len(header) + 1
            cur.append(row)
            cur_len += len(row) + 1
        if cur:
            body = f"{header}\n" + "\n".join(cur) if header else "\n".join(cur)
            chunks.append((header, body))
        return chunks


class CsvSplitter:
    def __init__(self, bind_headers: bool = True) -> None:
        self.bind_headers = bind_headers

    @property
    def kind_name(self) -> str:
        return ContentKind.CSV.value

    def can_handle(self, text: str, source_uri: str = "") -> bool:
        if source_uri.lower().endswith(".csv"):
            return True
        lines = [ln for ln in text.strip().splitlines() if ln.strip()]
        if len(lines) < 3:
            return False
        try:
            rows = list(csv.reader(lines[: min(6, len(lines))]))
        except csv.Error:
            return False
        return bool(rows) and len(rows[0]) >= 3 and all(len(r) == len(rows[0]) for r in rows[1:])

    def split(self, text: str, max_chars: int) -> List[Tuple[str, str]]:
        try:
            rows = list(csv.reader(io.StringIO(text.strip())))
        except csv.Error:
            return PlainTextSplitter().split(text, max_chars)
        if len(rows) < 2:
            return PlainTextSplitter().split(text, max_chars)

        def _fmt(row_list: List[List[str]]) -> str:
            out = io.StringIO()
            csv.writer(out, lineterminator="\n").writerows(row_list)
            return out.getvalue().rstrip("\n")

        header_row = rows[0]
        header_str = _fmt([header_row]) if self.bind_headers else ""
        if len(text) <= max_chars:
            return [(header_str, _fmt(rows))]

        chunks: List[Tuple[str, str]] = []
        cur: List[List[str]] = []
        cur_len = len(header_str) + 1
        for row in rows[1:]:
            row_s = _fmt([row])
            if cur and cur_len + len(row_s) + 1 > max_chars:
                batch = ([header_row] + cur) if self.bind_headers else cur
                chunks.append((header_str, _fmt(batch)))
                cur, cur_len = [], len(header_str) + 1
            cur.append(row)
            cur_len += len(row_s) + 1
        if cur:
            batch = ([header_row] + cur) if self.bind_headers else cur
            chunks.append((header_str, _fmt(batch)))
        return chunks


class PythonAstSplitter:
    @property
    def kind_name(self) -> str:
        return ContentKind.CODE_PYTHON.value

    def can_handle(self, text: str, source_uri: str = "") -> bool:
        s = text.strip()
        if not (
            source_uri.lower().endswith(".py")
            or re.search(r"^(?:def |async def |class |from \S+ import |import )", s, re.MULTILINE)
        ):
            return False
        try:
            ast.parse(s)
            return True
        except SyntaxError:
            return False

    def split(self, text: str, max_chars: int) -> List[Tuple[str, str]]:
        if len(text) <= max_chars:
            return [("", text)]
        try:
            tree = ast.parse(text)
        except SyntaxError:
            return PlainTextSplitter().split(text, max_chars)
        if not tree.body:
            return [("", text)]

        lines = text.splitlines(keepends=True)
        segments: List[str] = []
        prev_end = 0
        for node in tree.body:
            start = getattr(node, "lineno", 1) - 1
            decs = getattr(node, "decorator_list", [])
            if decs:
                start = min(start, min(getattr(d, "lineno", start + 1) - 1 for d in decs))
            end = getattr(node, "end_lineno", start + 1)
            if start > prev_end:
                gap = "".join(lines[prev_end:start])
                if gap.strip():
                    segments.append(gap)
            segments.append("".join(lines[start:end]))
            prev_end = end
        if prev_end < len(lines):
            tail = "".join(lines[prev_end:])
            if tail.strip():
                segments.append(tail)
        return _pack_segments(segments, max_chars, joiner="\n")


class DocumentHeadingSplitter:
    """Splits structured Markdown/outline documents on explicit line headings."""

    @property
    def kind_name(self) -> str:
        return ContentKind.DOCUMENT.value

    def can_handle(self, text: str, source_uri: str = "") -> bool:
        if source_uri.lower().endswith((".md", ".rst")):
            return True
        lines = [ln.strip() for ln in text.strip().splitlines() if ln.strip()]
        return sum(1 for ln in lines if _DOC_HEADING_RE.match(ln)) >= 2

    def split(self, text: str, max_chars: int) -> List[Tuple[str, str]]:
        if len(text) <= max_chars:
            return [("", text)]

        lines = text.splitlines()
        sections: List[Tuple[str, str]] = []
        cur_heading = ""
        cur_lines: List[str] = []
        for ln in lines:
            if _DOC_HEADING_RE.match(ln.strip()) and cur_lines:
                sections.append((cur_heading, "\n".join(cur_lines).strip()))
                cur_heading = ln.strip()
                cur_lines = [ln]
            else:
                if not cur_lines and _DOC_HEADING_RE.match(ln.strip()):
                    cur_heading = ln.strip()
                cur_lines.append(ln)
        if cur_lines:
            sections.append((cur_heading, "\n".join(cur_lines).strip()))

        chunks: List[Tuple[str, str]] = []
        buf: List[str] = []
        buf_hdr = ""
        buf_len = 0
        for hdr, sec in sections:
            if not sec:
                continue
            if len(sec) > max_chars:
                if buf:
                    chunks.append((buf_hdr, "\n\n".join(buf)))
                    buf, buf_hdr, buf_len = [], "", 0
                raw_paras = [p.strip() for p in re.split(r"\n\s*\n", sec) if p.strip()]
                paras: List[str] = []
                inner_budget = max(120, max_chars - len(hdr) - 4)
                for rp in raw_paras:
                    if len(rp) <= inner_budget:
                        paras.append(rp)
                    else:
                        paras.extend(recursive_boundary_split(rp, inner_budget))
                p_cur: List[str] = []
                p_len = len(hdr) + 2
                for p in paras:
                    if p_cur and p_len + len(p) + 2 > max_chars:
                        body = "\n\n".join(p_cur)
                        if hdr and not body.startswith(hdr):
                            body = f"{hdr}\n\n{body}"
                        chunks.append((hdr, body))
                        p_cur, p_len = [], len(hdr) + 2
                    p_cur.append(p)
                    p_len += len(p) + 2
                if p_cur:
                    body = "\n\n".join(p_cur)
                    if hdr and not body.startswith(hdr):
                        body = f"{hdr}\n\n{body}"
                    chunks.append((hdr, body))
                continue
            if buf and buf_len + len(sec) + 2 > max_chars:
                chunks.append((buf_hdr, "\n\n".join(buf)))
                buf, buf_hdr, buf_len = [], "", 0
            if not buf:
                buf_hdr = hdr
            buf.append(sec)
            buf_len += len(sec) + 2
        if buf:
            chunks.append((buf_hdr, "\n\n".join(buf)))
        return chunks or [("", text)]


# ---------------------------------------------------------------------------
# Pluggable Registry & StructuredUnitizer Facade
# ---------------------------------------------------------------------------


class UnitizerRegistry:
    """Ordered registry of pluggable :class:`ContentSplitter` plugins."""

    def __init__(self, fallback: Optional[ContentSplitter] = None) -> None:
        self._ordered: List[ContentSplitter] = []
        self._by_name: Dict[str, ContentSplitter] = {}
        self._fallback: ContentSplitter = fallback or PlainTextSplitter()
        self._by_name[self._fallback.kind_name] = self._fallback

    def register(self, splitter: ContentSplitter, *, prepend: bool = False) -> None:
        self._by_name[splitter.kind_name] = splitter
        self._ordered = [s for s in self._ordered if s.kind_name != splitter.kind_name]
        if prepend:
            self._ordered.insert(0, splitter)
        else:
            self._ordered.append(splitter)

    def get(self, kind_name: str) -> Optional[ContentSplitter]:
        return self._by_name.get(kind_name)

    def resolve(
        self,
        text: str,
        *,
        source_uri: str = "",
        explicit_kind: Optional[Union[ContentKind, str]] = None,
    ) -> ContentSplitter:
        if explicit_kind is not None:
            key = explicit_kind.value if isinstance(explicit_kind, ContentKind) else str(explicit_kind)
            found = self._by_name.get(key)
            if found is not None:
                return found
            raise KeyError(f"No ContentSplitter registered for kind {key!r}")
        if not text.strip():
            return self._fallback
        for splitter in self._ordered:
            if splitter.can_handle(text, source_uri=source_uri):
                return splitter
        return self._fallback

    @classmethod
    def default(cls, config: Optional[UnitizerConfig] = None) -> "UnitizerRegistry":
        cfg = config or UnitizerConfig()
        reg = cls(fallback=PlainTextSplitter())
        reg.register(JsonSplitter())
        reg.register(MarkdownTableSplitter(bind_headers=cfg.bind_table_headers))
        reg.register(CsvSplitter(bind_headers=cfg.bind_table_headers))
        reg.register(PythonAstSplitter())
        reg.register(DocumentHeadingSplitter())
        reg.register(PassthroughSplitter())
        return reg


@dataclass(frozen=True)
class SemanticUnit:
    unit_id: str
    fingerprint_64: int
    fingerprint_128: str
    content_kind: str
    group_id: str
    source_uri: str
    ordinal: int
    header_prefix: str
    text: str
    char_len: int
    token_estimate: int


@dataclass(frozen=True)
class UnitizationResult:
    units: List[SemanticUnit]
    detected_kind: Union[ContentKind, str]
    source_uri: str
    group_id: str
    total_chars: int

    def texts(self) -> List[str]:
        return [u.text for u in self.units]

    def fingerprints_64(self) -> List[int]:
        return [u.fingerprint_64 for u in self.units]


class StructuredUnitizer:
    """Delegates format detection & splitting cleanly to :class:`UnitizerRegistry`."""

    def __init__(
        self,
        config: Optional[UnitizerConfig] = None,
        registry: Optional[UnitizerRegistry] = None,
    ) -> None:
        self.config = config or UnitizerConfig()
        self.registry = registry or UnitizerRegistry.default(self.config)

    def register_splitter(self, splitter: ContentSplitter, *, prepend: bool = True) -> None:
        self.registry.register(splitter, prepend=prepend)

    def detect_kind(self, text: str, source_uri: str = "") -> Union[ContentKind, str]:
        splitter = self.registry.resolve(text, source_uri=source_uri)
        try:
            return ContentKind(splitter.kind_name)
        except ValueError:
            return splitter.kind_name

    def unitize(
        self,
        text: str,
        *,
        source_uri: str = "",
        group_id: Optional[str] = None,
        content_kind: Optional[Union[ContentKind, str]] = None,
        max_unit_chars: Optional[int] = None,
    ) -> UnitizationResult:
        max_chars = max_unit_chars or self.config.max_unit_chars
        splitter = self.registry.resolve(
            text, source_uri=source_uri, explicit_kind=content_kind
        )
        effective_group = group_id or source_uri or f"grp:{fingerprint_text(text)[1][:12]}"
        raw_chunks = splitter.split(text, max_chars)

        try:
            detected: Union[ContentKind, str] = ContentKind(splitter.kind_name)
        except ValueError:
            detected = splitter.kind_name

        units: List[SemanticUnit] = []
        for idx, (hdr, chunk_text) in enumerate(raw_chunks):
            fp64, fp128 = fingerprint_text(chunk_text)
            tok_est = max(1, int(round(len(chunk_text) / self.config.chars_per_token)))
            units.append(
                SemanticUnit(
                    unit_id=f"{effective_group}#u{idx}:{fp128[:10]}",
                    fingerprint_64=fp64,
                    fingerprint_128=fp128,
                    content_kind=splitter.kind_name,
                    group_id=effective_group,
                    source_uri=source_uri,
                    ordinal=idx,
                    header_prefix=hdr,
                    text=chunk_text,
                    char_len=len(chunk_text),
                    token_estimate=tok_est,
                )
            )

        return UnitizationResult(
            units=units,
            detected_kind=detected,
            source_uri=source_uri,
            group_id=effective_group,
            total_chars=len(text),
        )
