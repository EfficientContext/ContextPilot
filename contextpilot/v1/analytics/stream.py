"""Bounded-Memory Single-Pass Streaming Trace Analyzer.

Replaces v0.5's full-file-in-RAM offline log reader with a strictly O(W) memory
streaming pipeline that ingests arbitrarily large JSONL traces in a single pass
using a fixed sliding window (``deque(maxlen=window_size)``) and bounded session
dedup state.
"""

from __future__ import annotations

import hashlib
import json
from collections import OrderedDict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Deque, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union


@dataclass(frozen=True)
class StreamReport:
    """Aggregated prefix-sharing & duplicate tool-read diagnostics from a trace stream."""

    events_processed: int
    malformed_lines: int
    unique_sessions_observed: int
    total_chunks: int
    window_prefix_overlap_rate: float
    duplicate_tool_read_events: int
    duplicate_tool_chars_wasted: int
    total_prompt_tokens: int
    total_cached_tokens: int
    observed_cache_hit_rate: float
    peak_window_size: int


class StreamingTraceAnalyzer:
    """Single-pass bounded-memory trace analyzer for prefix & dedup opportunities."""

    def __init__(
        self,
        *,
        window_size: int = 64,
        max_tracked_sessions: int = 4096,
        max_hashes_per_session: int = 512,
    ) -> None:
        if window_size < 1:
            raise ValueError("window_size must be >= 1")
        if max_tracked_sessions < 1:
            raise ValueError("max_tracked_sessions must be >= 1")
        self.window_size = window_size
        self.max_tracked_sessions = max_tracked_sessions
        self.max_hashes_per_session = max_hashes_per_session

    @staticmethod
    def _fp64(item: Any) -> int:
        if isinstance(item, int):
            return item
        return int.from_bytes(
            hashlib.blake2b(str(item).encode("utf-8", errors="replace"), digest_size=8).digest(),
            "big",
        )

    def analyze_stream(
        self, events: Iterable[Union[Dict[str, Any], str]]
    ) -> StreamReport:
        """Analyze an arbitrary iterable of event dicts or JSONL lines in O(W) RAM."""
        window: Deque[Tuple[int, ...]] = deque(maxlen=self.window_size)
        # Bounded LRU of session_id -> OrderedDict[tool_hash, None]
        session_hashes: "OrderedDict[str, OrderedDict[str, None]]" = OrderedDict()

        events_processed = 0
        malformed_lines = 0
        total_chunks = 0
        shared_prefix_chunks = 0
        dup_tool_events = 0
        dup_tool_chars = 0
        total_prompt_tokens = 0
        total_cached_tokens = 0
        peak_window = 0
        seen_sessions: Set[str] = set()

        for raw in events:
            if isinstance(raw, str):
                stripped = raw.strip()
                if not stripped:
                    continue
                try:
                    ev = json.loads(stripped)
                except ValueError:
                    malformed_lines += 1
                    continue
                if not isinstance(ev, dict):
                    malformed_lines += 1
                    continue
            elif isinstance(raw, dict):
                ev = raw
            else:
                malformed_lines += 1
                continue

            events_processed += 1
            total_prompt_tokens += int(ev.get("prompt_tokens", 0) or 0)
            total_cached_tokens += int(ev.get("cached_tokens", 0) or 0)

            # 1. Sliding-window exact prefix overlap
            raw_chunks = ev.get("chunks") or ev.get("chunk_ids") or []
            if isinstance(raw_chunks, list) and raw_chunks:
                seq = tuple(self._fp64(c) for c in raw_chunks)
                total_chunks += len(seq)
                best_lcp = 0
                for prev in window:
                    lcp = 0
                    for a, b in zip(seq, prev):
                        if a == b:
                            lcp += 1
                        else:
                            break
                    if lcp > best_lcp:
                        best_lcp = lcp
                shared_prefix_chunks += best_lcp
                window.append(seq)
                if len(window) > peak_window:
                    peak_window = len(window)

            # 2. Multi-turn duplicate tool-result waste within bounded session LRU
            sid = str(ev.get("session_id") or "")
            if sid:
                if len(seen_sessions) < self.max_tracked_sessions * 4:
                    seen_sessions.add(sid)
                tool_outputs = ev.get("tool_results") or []
                if isinstance(tool_outputs, list) and tool_outputs:
                    s_map = session_hashes.get(sid)
                    if s_map is None:
                        while len(session_hashes) >= self.max_tracked_sessions:
                            session_hashes.popitem(last=False)
                        s_map = OrderedDict()
                        session_hashes[sid] = s_map
                    else:
                        session_hashes.move_to_end(sid)

                    for out in tool_outputs:
                        text = out if isinstance(out, str) else json.dumps(out, sort_keys=True)
                        h = hashlib.blake2b(
                            text.encode("utf-8", errors="replace"), digest_size=12
                        ).hexdigest()
                        if h in s_map:
                            dup_tool_events += 1
                            dup_tool_chars += len(text)
                            s_map.move_to_end(h)
                        else:
                            if len(s_map) >= self.max_hashes_per_session:
                                s_map.popitem(last=False)
                            s_map[h] = None

        overlap_rate = (shared_prefix_chunks / total_chunks) if total_chunks > 0 else 0.0
        obs_hit = (
            (total_cached_tokens / total_prompt_tokens) if total_prompt_tokens > 0 else 0.0
        )
        return StreamReport(
            events_processed=events_processed,
            malformed_lines=malformed_lines,
            unique_sessions_observed=len(seen_sessions),
            total_chunks=total_chunks,
            window_prefix_overlap_rate=round(overlap_rate, 4),
            duplicate_tool_read_events=dup_tool_events,
            duplicate_tool_chars_wasted=dup_tool_chars,
            total_prompt_tokens=total_prompt_tokens,
            total_cached_tokens=total_cached_tokens,
            observed_cache_hit_rate=round(obs_hit, 4),
            peak_window_size=peak_window,
        )

    def analyze_jsonl_file(self, path: Union[str, Path]) -> StreamReport:
        """Stream a JSONL trace file line-by-line from disk with O(W) memory."""
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            return self.analyze_stream(fh)
