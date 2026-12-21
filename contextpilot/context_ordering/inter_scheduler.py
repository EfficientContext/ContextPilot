"""
Inter-Context Scheduler (ContextPilot Paper Algorithm)

This module implements the scheduling algorithm described in the ContextPilot paper:
1. Reuses search paths obtained during context ordering (no redundant tree lookups)
2. Groups contexts by the first element of their search path, naturally separating cache regions
3. Sorts contexts within each group by path length descending, with lexicographic tiebreaker

This avoids the O(N log M) tree rescanning overhead of existing methods.
"""

from typing import List, Tuple, Any, Dict, Optional
from collections import defaultdict


def partition_subtrees_for_workers(
    subtrees: List[List[int]],
    num_workers: int,
    base_cache_key: Optional[str] = None,
) -> List[Dict[str, Any]]:
    """Subtree-Partitioned Concurrency via LPT bin-packing.

    Assigns whole independent root subtrees to worker queues (largest subtrees
    first) so that:
      - Across workers (inter-subtree): executes in parallel for full throughput.
      - Within each worker (intra-subtree): executes strictly serially so sibling
        requests never race on cold-start prefix writes (eliminating thundering herd).
      - Optional per-worker ``prompt_cache_key`` isolates routing buckets to reduce
        cloud backend replica overflow under concurrent load.

    Args:
        subtrees: Ordered list of independent root subtrees (each a list of
            context indices in DFS pre-order).
        num_workers: Number of concurrent worker queues (>= 1).
        base_cache_key: Optional cache-key prefix; when set, worker ``w`` gets
            ``f"{base_cache_key}-w{w}"``.

    Returns:
        List of worker bucket dicts with keys ``worker_id``, ``indices``,
        ``subtrees``, and ``prompt_cache_key``.
    """
    if num_workers < 1:
        raise ValueError(f"num_workers must be >= 1, got {num_workers}")

    buckets: List[Dict[str, Any]] = [
        {
            "worker_id": w,
            "indices": [],
            "subtrees": [],
            "prompt_cache_key": f"{base_cache_key}-w{w}" if base_cache_key else None,
        }
        for w in range(num_workers)
    ]
    loads = [0] * num_workers

    # Longest-Processing-Time (LPT) assignment of whole subtrees
    for st in sorted(subtrees, key=lambda s: (-len(s), s[0] if s else -1)):
        if not st:
            continue
        w = min(range(num_workers), key=lambda k: (loads[k], k))
        buckets[w]["indices"].extend(st)
        buckets[w]["subtrees"].append(list(st))
        loads[w] += len(st)

    return [b for b in buckets if b["indices"]]


class InterContextScheduler:
    """
    Schedules context execution to maximize prefix-cache residency.

    Supports two scheduling modes:
    - ``"dfs_preorder"`` (default): builds an exact prefix trie over reordered
      contexts and traverses subtrees in descending-size DFS pre-order so queries
      sharing the deepest prefix always execute consecutively under finite cache
      windows (avoiding depth-level cross-branch cache thrashing).
    - ``"path_length"`` (legacy): groups by first search-path child and sorts by
      path length descending with lexicographic tiebreaker.
    """

    def __init__(self, schedule_mode: str = "dfs_preorder"):
        if schedule_mode not in ("dfs_preorder", "path_length"):
            raise ValueError(
                f"Unknown schedule_mode={schedule_mode!r}; expected 'dfs_preorder' or 'path_length'"
            )
        self.schedule_mode = schedule_mode
    
    def schedule_contexts(
        self, 
        clustering_result: Any
    ) -> Tuple[List, List, List, List]:
        """
        Schedule contexts using search-path-based grouping and sorting.
        
        Args:
            clustering_result: An object containing `search_paths`, `reordered_prompts`,
                             and `original_prompts` from the clustering stage

        Returns:
            A tuple of (scheduled_reordered, scheduled_originals, final_index_mapping, 
                       all_groups_with_info)
        """
        reordered_contexts = clustering_result.reordered_prompts
        original_contexts = clustering_result.original_prompts
        search_paths = clustering_result.search_paths

        if self.schedule_mode == "dfs_preorder" and reordered_contexts:
            final_index_mapping, subtrees = self._build_prefix_trie_dfs(
                reordered_contexts
            )
            all_groups_with_info = [(len(st), st) for st in subtrees]
            scheduled_reordered = [reordered_contexts[i] for i in final_index_mapping]
            scheduled_originals = [original_contexts[i] for i in final_index_mapping]
            return (
                scheduled_reordered,
                scheduled_originals,
                final_index_mapping,
                all_groups_with_info,
            )

        # Legacy path-length mode
        # Step 1: Group contexts by the first child index in their search path
        # This naturally separates cache regions - O(N) complexity
        groups_by_root = self._group_by_root_prefix(search_paths)
        
        # Step 2: Sort by path length in descending order within each group
        # Ensures longer prefix matches execute before shorter ones
        sorted_groups = self._sort_groups_by_path_length(
            groups_by_root, search_paths, reordered_contexts
        )
        
        # Step 3: Build groups list sorted by size (largest first) for deterministic ordering
        all_groups_with_info = []
        for group_indices in sorted_groups:
            all_groups_with_info.append((0, group_indices))  # Score placeholder for API compatibility
        
        # Sort groups by size (largest first), then by first index for deterministic ordering
        all_groups_with_info.sort(key=lambda x: (-len(x[1]), x[1][0] if x[1] else float('inf')))
        
        # Step 4: Create final ordering
        final_index_mapping = [idx for _, group in all_groups_with_info for idx in group]
        
        scheduled_reordered = [reordered_contexts[i] for i in final_index_mapping]
        scheduled_originals = [original_contexts[i] for i in final_index_mapping]
        
        return scheduled_reordered, scheduled_originals, final_index_mapping, all_groups_with_info

    @staticmethod
    def _build_prefix_trie_dfs(
        contexts: List[List[Any]],
    ) -> Tuple[List[int], List[List[int]]]:
        """Build an exact prefix trie over reordered sequences and traverse in DFS pre-order.

        Returns:
            ``(flat_dfs_indices, root_subtrees)`` where each subtree in
            ``root_subtrees`` is an independent root-level prefix group ordered
            in DFS pre-order (largest branches first, deterministic tie-breaking).
        """
        root: Dict[str, Any] = {"cnt": 0, "leaves": [], "children": {}}
        for idx, seq in enumerate(contexts):
            cur = root
            cur["cnt"] += 1
            for tok in seq:
                ch = cur["children"].get(tok)
                if ch is None:
                    ch = {"cnt": 0, "leaves": [], "children": {}}
                    cur["children"][tok] = ch
                cur = ch
                cur["cnt"] += 1
            cur["leaves"].append(idx)

        def _root_sort_key(kv: Tuple[Any, Dict[str, Any]]) -> Tuple[int, str]:
            return (-kv[1]["cnt"], str(kv[0]))

        def _child_sort_key(kv: Tuple[Any, Dict[str, Any]]) -> Tuple[int, str]:
            # Ascending subtree size within each root subtree (Pareto-dominant:
            # identical hit rate on Radix caches, ~2x higher on lazy-LCP caches)
            return (kv[1]["cnt"], str(kv[0]))

        def _collect_dfs(node: Dict[str, Any], out: List[int]) -> None:
            out.extend(node["leaves"])
            for _, ch in sorted(node["children"].items(), key=_child_sort_key):
                _collect_dfs(ch, out)

        subtrees: List[List[int]] = []
        for _, ch in sorted(root["children"].items(), key=_root_sort_key):
            st_list: List[int] = []
            _collect_dfs(ch, st_list)
            if st_list:
                subtrees.append(st_list)
        if root["leaves"]:
            subtrees.append(list(root["leaves"]))

        flat = [i for st in subtrees for i in st]
        return flat, subtrees

    def _group_by_root_prefix(
        self, 
        search_paths: List[List[int]]
    ) -> Dict[int, List[int]]:
        """
        Group contexts by the first child index in their search path.
        
        This O(N) operation naturally separates contexts into cache regions
        based on which child of the root they belong to. The first element of
        the search path is the child index (0, 1, 2, ...) indicating which
        child of the root to follow.
        
        Args:
            search_paths: List of search paths (child indices) for each context
            
        Returns:
            Dictionary mapping first child index to list of context indices
        """
        groups = defaultdict(list)
        
        for context_idx, path in enumerate(search_paths):
            if len(path) >= 1:
                # Group by first child index (which child of root)
                group_key = path[0]
                groups[group_key].append(context_idx)
            else:
                # Empty path - group separately
                groups[-1].append(context_idx)
        
        return groups

    def _sort_groups_by_path_length(
        self, 
        groups_by_root: Dict[int, List[int]], 
        search_paths: List[List[int]],
        contexts: List[List[int]]
    ) -> List[List[int]]:
        """
        Sort contexts within each group by path length descending,
        with lexicographic tiebreaker for equal-length paths.
        
        Primary key (length descending): longer prefix matches first.
        Secondary key (lexicographic): among equal-length paths, groups
        contexts sharing deeper path prefixes adjacently to maximize LCP.
        
        Total complexity: O(N * L * log N) across all groups (L = tree depth)
        
        Args:
            groups_by_root: Groups of context indices by root prefix
            search_paths: Search paths for each context
            contexts: Reordered contexts (unused)
            
        Returns:
            List of sorted groups
        """
        sorted_groups = []
        
        for root_prefix, group_indices in groups_by_root.items():
            sorted_group = sorted(
                group_indices,
                key=lambda idx: (-len(search_paths[idx]), search_paths[idx], idx)
            )
            sorted_groups.append(sorted_group)
        
        return sorted_groups
