"""
Fixed page groups for image RAG.

Problem: a retriever returns a slightly different set of pages (or frames)
for every question, even for questions about the same scene. Prefix caching
only reuses an identical prompt start, and on hybrid linear-attention models
(Qwen3.5 / Qwen3.8) it only restores state at a previous request's boundary,
so near-identical page sets reuse almost nothing.

:func:`expand_to_groups` cuts each source document (a manga chapter, a video)
into fixed groups of ``group_size`` consecutive pages and returns every group
that holds a retrieved page. Two questions about the same scene then fetch
exactly the same pages, and the live-index reorder
(:func:`~contextpilot.multimodal.api.reorder_blocks`) puts pages it has
already seen first, so the prompt start matches an earlier prompt.

Most callers do not call this directly: pass ``source=`` (and optionally
``group_size=``) to :func:`~contextpilot.multimodal.api.optimize_multimodal`
or :func:`~contextpilot.multimodal.api.reorder_blocks`.

Measured on Qwen3.8-27B-FP8 / vLLM with 59 multi-page manga questions
(``research/mm`` in the repository): top-2 search hits expanded to groups of
6 pages sent as many pages as "top 4 hits plus one neighbour each side" but
served 38% of prompt tokens from the prefix cache instead of 5%, with about
30% less prefill and the same accuracy. With chapters mixed in one stream the
GPU cache alone held too few prompts (18%); adding vLLM's CPU KV offloading
brought it back to 34%.
"""

from __future__ import annotations

from typing import Dict, List, Sequence

from .blocks import ImageBlock
from .prompt import true_order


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
