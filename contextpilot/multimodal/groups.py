"""
Fixed page groups and an "extend" prefix planner for image RAG.

Problem: a retriever returns a slightly different set of pages (or frames)
for every question, even for questions about the same scene. Prefix caching
only reuses an identical prompt start, and on hybrid linear-attention models
(Qwen3.5 / Qwen3.8) it only restores state at a previous request's boundary,
so near-identical page sets reuse almost nothing.

Two steps fix that without changing the model:

1. :func:`expand_to_groups` cuts each source document (a manga chapter, a
   video) into fixed groups of ``group_size`` consecutive pages and returns
   every group that holds a retrieved page. Two questions about the same
   scene then fetch exactly the same pages.
2. :class:`PrefixPlanner` remembers the page lists it has sent. For a new
   request it starts with the longest earlier list whose pages are all in
   this request, in exactly the same order, then adds the new pages in true
   order. The prompt start is then byte-identical to an earlier prompt, which
   is the boundary the engine can reuse.

Measured on Qwen3.8-27B-FP8 / vLLM with 59 multi-page manga questions
(``research/mm`` in the repository): top-2 search hits expanded to groups of
6 pages sent as many pages as "top 4 hits plus one neighbour each side" but
served 38% of prompt tokens from the prefix cache instead of 5%, with about
30% less prefill and the same accuracy. With chapters mixed in one stream the
GPU cache alone held too few prompts (18%); adding vLLM's CPU KV offloading
brought it back to 34%.

    from contextpilot.multimodal import expand_to_groups, PrefixPlanner

    planner = PrefixPlanner()
    pages = expand_to_groups(retrieved, chapter_pages, group_size=6)
    displayed = planner.plan(pages, scope=chapter_id)
"""

from __future__ import annotations

from collections import OrderedDict
from typing import Any, Dict, Hashable, List, Optional, Sequence, Tuple

from .blocks import ImageBlock
from .prompt import (
    DEFAULT_HINT_TEMPLATE,
    DEFAULT_IN_ORDER_TEMPLATE,
    DEFAULT_INTRO,
    DEFAULT_SYSTEM_INSTRUCTION,
    build_multimodal_messages,
    true_order,
)


def _unique(blocks: Sequence[ImageBlock]) -> List[ImageBlock]:
    seen, out = set(), []
    for b in blocks:
        if b.key not in seen:
            seen.add(b.key)
            out.append(b)
    return out


def expand_to_groups(
    hits: Sequence[ImageBlock],
    source: Sequence[ImageBlock],
    *,
    group_size: int = 6,
) -> List[ImageBlock]:
    """Replace each retrieved page by the fixed group of pages it belongs to.

    Args:
        hits: retrieved pages (any order).
        source: every page of the document the hits come from (one chapter,
            one video). Groups are cut along its true order
            (:func:`~contextpilot.multimodal.prompt.true_order`): pages 0 to
            ``group_size - 1`` form the first group, and so on. The last group
            may be shorter.
        group_size: pages per group. 6 worked best on manga (4 lost evidence).

    Returns:
        The union of the groups, in true order, without duplicates. A hit that
        is not in ``source`` is kept on its own.
    """
    if group_size < 1:
        raise ValueError(f"group_size must be >= 1, got {group_size}")
    pages = _unique(true_order(source))
    pos = {b.key: i for i, b in enumerate(pages)}
    picked: Dict[str, ImageBlock] = {}
    strays: List[ImageBlock] = []
    for h in hits:
        i = pos.get(h.key)
        if i is None:
            strays.append(h)
            continue
        start = (i // group_size) * group_size
        for b in pages[start:start + group_size]:
            picked.setdefault(b.key, b)
    grouped = [b for b in pages if b.key in picked]
    return grouped + true_order([b for b in _unique(strays) if b.key not in picked])


class PrefixPlanner:
    """Order each request so it starts with an earlier request's exact pages.

    The planner keeps the page lists it returned (newest last, at most
    ``max_history`` per planner, least recently used dropped first). For a new
    request it finds the longest remembered list whose pages are all in the
    request, keeps that list's order, and appends the remaining pages in true
    order. With no fitting list the request is shown in true order.

    ``scope`` keeps unrelated documents apart (e.g. one scope per chapter or
    per video); lists from one scope are never used for another.
    """

    def __init__(self, max_history: int = 256):
        if max_history < 1:
            raise ValueError(f"max_history must be >= 1, got {max_history}")
        self.max_history = max_history
        self._history: "OrderedDict[Tuple[Hashable, Tuple[str, ...]], None]" = OrderedDict()

    def reset(self) -> None:
        self._history.clear()

    def plan(self, blocks: Sequence[ImageBlock], *, scope: Hashable = None) -> List[ImageBlock]:
        """Return ``blocks`` in prefix-sharing order and remember the result."""
        blocks = _unique(blocks)
        by_key = {b.key: b for b in blocks}
        keys = set(by_key)
        best: Optional[Tuple[Hashable, Tuple[str, ...]]] = None
        for entry in self._history:
            s, prev = entry
            if s == scope and (best is None or len(prev) > len(best[1])) and keys.issuperset(prev):
                best = entry
        base = list(best[1]) if best else []
        rest = true_order([b for b in blocks if b.key not in set(base)])
        out = [by_key[k] for k in base] + rest
        if best is not None:
            self._history.move_to_end(best)
        self._remember((scope, tuple(b.key for b in out)))
        return out

    def _remember(self, entry: Tuple[Hashable, Tuple[str, ...]]) -> None:
        self._history[entry] = None
        self._history.move_to_end(entry)
        while len(self._history) > self.max_history:
            self._history.popitem(last=False)


_default_planner: Optional[PrefixPlanner] = None


def _get_planner() -> PrefixPlanner:
    global _default_planner
    if _default_planner is None:
        _default_planner = PrefixPlanner()
    return _default_planner


def optimize_multimodal_grouped(
    hits: Sequence[ImageBlock],
    source: Sequence[ImageBlock],
    query: str,
    *,
    group_size: int = 6,
    planner: Optional[PrefixPlanner] = None,
    scope: Hashable = None,
    order_hint: str = "sentence",
    system_instruction: Optional[str] = DEFAULT_SYSTEM_INSTRUCTION,
    intro: Optional[str] = DEFAULT_INTRO,
    hint_template: str = DEFAULT_HINT_TEMPLATE,
    in_order_template: Optional[str] = DEFAULT_IN_ORDER_TEMPLATE,
    extra_suffix: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Expand hits to fixed groups, plan the order, and build chat messages.

    ``planner`` defaults to a module-level :class:`PrefixPlanner`; pass your
    own to control its lifetime. Send requests about the same document to the
    same planner and the same engine, so the remembered prefixes are cached.
    Remaining arguments go to
    :func:`~contextpilot.multimodal.prompt.build_multimodal_messages`.
    """
    planner = planner or _get_planner()
    displayed = planner.plan(expand_to_groups(hits, source, group_size=group_size), scope=scope)
    return build_multimodal_messages(
        displayed,
        query,
        system_instruction=system_instruction,
        intro=intro,
        order_hint=order_hint,
        hint_template=hint_template,
        in_order_template=in_order_template,
        extra_suffix=extra_suffix,
    )
