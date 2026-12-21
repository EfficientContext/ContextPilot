"""
Generic Structural Atomic-Group Reordering (Domain-Agnostic).

Packs elements sharing a caller-supplied structural group key (e.g., document ID,
matter ID, file ID) into indivisible atomic super-nodes before cross-request
prefix-tree reordering, then unpacks them afterward. This preserves intra-group
physical contiguity while retaining cross-request prefix sharing.
"""

from __future__ import annotations

import hashlib
from typing import Any, Callable, Dict, Hashable, List, Optional, Sequence, Tuple


def _super_node_id(group_id: Hashable, members: Tuple[Any, ...]) -> str:
    """Deterministic string super-node identifier for a group and ordered member tuple."""
    digest = hashlib.sha256(
        "\x1f".join(str(m) for m in members).encode("utf-8")
    ).hexdigest()[:16]
    return f"__grp__:{group_id}:{digest}"


def pack_atomic_groups(
    context: Sequence[Any],
    group_of: Dict[Any, Hashable],
    *,
    intra_group_sort_key: Optional[Callable[[Any], Any]] = None,
) -> Tuple[List[Any], Dict[Any, List[Any]]]:
    """Pack a single context's elements into atomic super-nodes by ``group_of``.

    Elements that share the same ``group_id`` are collapsed into a single
    atomic super-node positioned at the group's earliest appearance in
    ``context``. Elements not present in ``group_of`` remain standalone.

    Args:
        context: Ordered sequence of element IDs or document strings.
        group_of: Mapping from element -> structural group identifier.
        intra_group_sort_key: Optional deterministic sort key applied within
            each group (e.g., canonical section/chunk index). When omitted,
            elements keep their original relative order in ``context``.

    Returns:
        ``(packed_sequence, super_node_to_members)`` where unpacking via
        :func:`unpack_atomic_groups` is lossless.
    """
    grouped_members: Dict[Hashable, List[Any]] = {}
    group_order: List[Tuple[str, Any]] = []  # ("group", gid) or ("solo", elem)
    seen_groups: set = set()

    for elem in context:
        if elem in group_of:
            gid = group_of[elem]
            if gid not in seen_groups:
                seen_groups.add(gid)
                grouped_members[gid] = []
                group_order.append(("group", gid))
            grouped_members[gid].append(elem)
        else:
            group_order.append(("solo", elem))

    packed: List[Any] = []
    super_to_members: Dict[Any, List[Any]] = {}

    for kind, key in group_order:
        if kind == "solo":
            packed.append(key)
        else:
            members = grouped_members[key]
            if intra_group_sort_key is not None:
                members = sorted(members, key=intra_group_sort_key)
            sid = _super_node_id(key, tuple(members))
            packed.append(sid)
            super_to_members[sid] = members

    return packed, super_to_members


def pack_batch_atomic_groups(
    contexts: Sequence[Sequence[Any]],
    group_of: Dict[Any, Hashable],
    *,
    intra_group_sort_key: Optional[Callable[[Any], Any]] = None,
) -> Tuple[List[List[Any]], Dict[Any, List[Any]]]:
    """Pack a batch of contexts into atomic super-nodes sharing a unified ID map."""
    packed_batch: List[List[Any]] = []
    unified_map: Dict[Any, List[Any]] = {}
    for ctx in contexts:
        packed, s2m = pack_atomic_groups(
            ctx, group_of, intra_group_sort_key=intra_group_sort_key
        )
        packed_batch.append(packed)
        unified_map.update(s2m)
    return packed_batch, unified_map


def unpack_atomic_groups(
    reordered_packed: Sequence[Any],
    super_to_members: Dict[Any, List[Any]],
) -> List[Any]:
    """Expand a reordered super-node sequence back to the flat element sequence."""
    out: List[Any] = []
    for item in reordered_packed:
        if item in super_to_members:
            out.extend(super_to_members[item])
        else:
            out.append(item)
    return out
