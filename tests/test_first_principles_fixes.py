"""
Unit & Regression Tests for the 5 Domain-Agnostic First-Principles Fixes:
  1. Cloud segmented message framing + conditional relevance hint + OpenAI Responses API adapter.
  2. Prefix-first two-phase hierarchical tree search (prevents LCP=0 sibling preemption).
  3. Prefix-trie DFS pre-order batch scheduling + LPT subtree-partitioned concurrency.
  4. Generic structural atomic-group reordering (preserves intra-group contiguity).
  5. Multi-turn Prefix-Frozen exact chunk deduplication (CDC off by default, strict net-positive gate).
"""

import pytest

import contextpilot as cp
from contextpilot.api import build_cloud_messages, optimize_batch_partitioned
from contextpilot.context_ordering import (
    InterContextScheduler,
    pack_atomic_groups,
    unpack_atomic_groups,
    partition_subtrees_for_workers,
)
from contextpilot.dedup import ExactChunkDeduplicator
from contextpilot.dedup.block_dedup import _dedup_text, DedupResult
from contextpilot.server.cloud_adapters import OpenAIAdapter, TTLTier
from contextpilot.server.live_index import ContextPilot


# ---------------------------------------------------------------------------
# Fix 1: Cloud segmented messages + conditional hint + Responses API adapter
# ---------------------------------------------------------------------------


class TestCloudSegmentedFraming:
    def test_unreordered_suppresses_relevance_hint(self):
        docs = ["doc A text", "doc B text", "doc C text"]
        msgs = build_cloud_messages(
            docs, docs, "What is the cap?", cloud_format="openai_responses"
        )
        assert len(msgs) == 4
        assert [m["role"] for m in msgs] == ["developer", "developer", "developer", "user"]
        assert "Relevance order" not in msgs[-1]["content"]
        assert msgs[-1]["content"] == "Question: What is the cap?"

    def test_reordered_places_hint_only_in_trailing_user_message(self):
        orig = ["doc A", "doc B", "doc C"]
        reordered = ["doc B", "doc C", "doc A"]
        msgs = build_cloud_messages(
            reordered, orig, "Summarize", cloud_format="openai_responses"
        )
        assert [m["content"] for m in msgs[:3]] == reordered
        assert "Relevance order (1-based): #3 > #1 > #2" in msgs[-1]["content"]
        assert all("Relevance order" not in m["content"] for m in msgs[:3])

    def test_anthropic_format_marks_last_doc_ephemeral(self):
        docs = ["d1", "d2"]
        msgs = build_cloud_messages(docs, docs, "Q", cloud_format="anthropic")
        assert len(msgs) == 1
        blocks = msgs[0]["content"]
        assert len(blocks) == 3
        assert "cache_control" not in blocks[0]
        assert blocks[1]["cache_control"] == {"type": "ephemeral"}
        assert blocks[2]["text"] == "Question: Q"

    def test_deepseek_chat_suppresses_dangling_hint_unless_anchored(self):
        orig = ["chunk A", "chunk B"]
        reordered = ["chunk B", "chunk A"]
        msgs = build_cloud_messages(
            reordered, orig, "Find clause", cloud_format="deepseek_chat"
        )
        assert len(msgs) == 1 and msgs[0]["role"] == "user"
        assert "Relevance order" not in msgs[0]["content"]
        assert msgs[0]["content"].endswith("Question: Find clause")

        anchored = build_cloud_messages(
            reordered,
            orig,
            "Find clause",
            cloud_format="deepseek_chat",
            include_relevance_hint="always",
        )
        assert "[#1]\nchunk B" in anchored[0]["content"]
        assert "Relevance order (1-based): #2 > #1" in anchored[0]["content"]

    def test_openai_adapter_responses_api_and_usage_parsing(self):
        adapter = OpenAIAdapter(use_responses_api=True, prompt_cache_key="eval-k1")
        assert adapter.get_target_path() == "/v1/responses"

        payload = adapter.build_responses_payload(
            model="gpt-6.2-sol",
            instructions="Extract exact citations.",
            reordered_docs=["chunk2", "chunk1"],
            original_docs=["chunk1", "chunk2"],
            query="Find assignment clause",
        )
        assert payload["prompt_cache_key"] == "eval-k1"
        assert [m["role"] for m in payload["input"]] == ["developer", "developer", "user"]
        assert "#2 > #1" in payload["input"][-1]["content"]

        metrics = adapter.parse_cache_metrics({
            "usage": {
                "input_tokens": 4200,
                "output_tokens": 150,
                "input_tokens_details": {"cached_tokens": 3900},
            }
        })
        assert metrics.input_tokens == 4200
        assert metrics.cache_read_tokens == 3900
        assert metrics.cache_creation_tokens == 300
        assert metrics.output_tokens == 150

    def test_openai_adapter_inject_cache_key_without_mutating(self):
        adapter = OpenAIAdapter(prompt_cache_key="bucket-w0")
        adapter.configured_ttl = TTLTier.LONG
        body = {"model": "gpt-6.2-sol", "input": []}
        out = adapter.inject_cache_control(body, set())
        assert out["prompt_cache_key"] == "bucket-w0"
        assert out["prompt_cache_retention"] == "24h"
        assert "prompt_cache_key" not in body


# ---------------------------------------------------------------------------
# Fix 2: Prefix-first two-phase hierarchical search (no LCP=0 preemption)
# ---------------------------------------------------------------------------


class TestPrefixFirstHierarchicalSearch:
    def test_lcp_ge_1_child_beats_higher_unordered_overlap_lcp_0_sibling(self):
        """Regression test for live_index.py non-prefix preemption bug.

        Tree contains two root children:
          - Child A: [100, 101, 200, 201, 202]  (shares leading prefix [100, 101] with query!)
          - Child B: [999, 100, 101, 300, 301]  (shares 4 unordered items with query,
            including 100, 101, 300, 301, EXCEPT its root doc 999 is NOT in query -> LCP=0!)

        Query: [100, 101, 300, 301, 400]
          - Legacy unordered-distance search picked Child B (4/5 overlap) and then got
            has_prefix=False (0 KV-cache prefix reuse!).
          - Prefix-first two-phase search MUST pick Child A (has_prefix=True, LCP=2!).
        """
        pilot = ContextPilot(use_gpu=False)
        # Seed two disjoint-root initial contexts so both become direct root children
        pilot.build_and_schedule(
            [
                [100, 101, 200, 201, 202],
                [999, 888, 300, 301, 302],
            ]
        )
        # Ensure node_docs reflect the exact regression scenario
        root = pilot.nodes[pilot.root_id]
        assert len(root.children) == 2
        c0, c1 = root.children[0], root.children[1]
        pilot.nodes[c0].doc_ids = [100, 101, 200, 201, 202]
        pilot.metadata[c0].doc_ids = [100, 101, 200, 201, 202]
        pilot.nodes[c1].doc_ids = [999, 100, 101, 300, 301]
        pilot.metadata[c1].doc_ids = [999, 100, 101, 300, 301]

        query = [100, 101, 300, 301, 400]
        path, matched_id, overlap, has_prefix = pilot.search(query)
        assert has_prefix is True
        assert matched_id == c0
        assert overlap == 2

    def test_token_weighted_prefix_prefers_heavier_shared_prefix(self):
        pilot = ContextPilot(use_gpu=False)
        pilot.build_and_schedule(
            [
                ["short_a", "short_b", "x1", "x2"],
                ["heavy_root", "y1", "y2", "y3"],
            ]
        )
        query = ["short_a", "short_b", "heavy_root", "z1"]
        # heavy_root alone is 2000 tokens vs short_a + short_b = 200 tokens
        reordered, _ = pilot.reorder(
            query,
            token_lens={"short_a": 100, "short_b": 100, "heavy_root": 2000, "z1": 100},
        )
        assert reordered[0][0] == "heavy_root"


# ---------------------------------------------------------------------------
# Fix 3: Prefix-trie DFS pre-order + Subtree-Partitioned Concurrency
# ---------------------------------------------------------------------------


class TestDfsPreorderAndSubtreePartitioning:
    def test_dfs_preorder_beats_depth_level_under_finite_cache_window(self):
        """Under cache window w=2, DFS keeps branch A together and branch B together,
        whereas depth-level interleaves deep leaves of A and B and thrashes cache."""
        seqs = [
            ["R", "A", "A1", "A2"],  # depth 4 branch A
            ["R", "A", "A1"],        # depth 3 branch A
            ["R", "B", "B1", "B2"],  # depth 4 branch B
            ["R", "B", "B1"],        # depth 3 branch B
        ]
        dfs_order, subtrees = InterContextScheduler._build_prefix_trie_dfs(seqs)
        assert len(subtrees) == 1  # shared root "R"
        ordered = [seqs[i] for i in dfs_order]

        def prefix_hits_win1(seq_list):
            hits = 0
            for prev, cur in zip(seq_list, seq_list[1:]):
                for a, b in zip(prev, cur):
                    if a == b:
                        hits += 1
                    else:
                        break
            return hits

        # Legacy depth-level order: depth 4s first [0, 2], then depth 3s [1, 3]
        legacy_order = [seqs[0], seqs[2], seqs[1], seqs[3]]
        assert prefix_hits_win1(ordered) > prefix_hits_win1(legacy_order)

    def test_partition_subtrees_for_workers_preserves_whole_subtrees_and_keys(self):
        subtrees = [
            [0, 1, 2, 3, 4],  # len 5
            [5, 6, 7, 8],     # len 4
            [9, 10, 11],      # len 3
            [12, 13],         # len 2
            [14],             # len 1
        ]
        buckets = partition_subtrees_for_workers(
            subtrees, num_workers=2, base_cache_key="batch-cuad"
        )
        assert len(buckets) == 2
        # LPT loads: w0 gets 5+2+1=8 (or 5+3=8), w1 gets 4+3=7 (or 4+2+1=7)
        loads = sorted(len(b["indices"]) for b in buckets)
        assert loads == [7, 8]
        # Distinct per-worker cache keys
        assert {b["prompt_cache_key"] for b in buckets} == {
            "batch-cuad-w0",
            "batch-cuad-w1",
        }
        # Every original subtree appears intact and contiguous inside exactly one worker
        for st in subtrees:
            containing = [b for b in buckets if st in b["subtrees"]]
            assert len(containing) == 1

    def test_optimize_batch_partitioned_end_to_end(self):
        all_docs = [
            ["C1_a", "C1_b", "C1_c"],
            ["C2_a", "C2_b", "C2_c"],
            ["C1_b", "C1_a", "C1_d"],
            ["C2_b", "C2_a", "C2_d"],
        ]
        all_queries = ["Q0", "Q1", "Q2", "Q3"]
        buckets = optimize_batch_partitioned(
            all_docs,
            all_queries,
            num_workers=2,
            base_cache_key="test-batch",
            cloud_format="openai_responses",
        )
        seen_orig = [
            it["original_index"] for b in buckets for it in b["items"]
        ]
        assert sorted(seen_orig) == [0, 1, 2, 3]
        assert all(b["prompt_cache_key"].startswith("test-batch-w") for b in buckets)
        # All items use per-chunk developer framing
        for b in buckets:
            for it in b["items"]:
                assert [m["role"] for m in it["messages"][:-1]] == [
                    "developer",
                    "developer",
                    "developer",
                ]
                assert it["messages"][-1]["role"] == "user"


# ---------------------------------------------------------------------------
# Fix 4: Generic structural atomic-group reordering
# ---------------------------------------------------------------------------


class TestAtomicGroupReordering:
    def test_pack_and_unpack_is_lossless_and_keeps_groups_contiguous(self):
        ctx = ["m1_c1", "m2_c1", "m1_c2", "solo_x", "m2_c2"]
        group_of = {"m1_c1": "m1", "m1_c2": "m1", "m2_c1": "m2", "m2_c2": "m2"}
        packed, s2m = pack_atomic_groups(ctx, group_of)
        assert len(packed) == 3  # m1 super-node, m2 super-node, solo_x
        unpacked = unpack_atomic_groups(packed, s2m)
        assert unpacked == ["m1_c1", "m1_c2", "m2_c1", "m2_c2", "solo_x"]

    def test_pilot_reorder_with_group_of_never_shatters_matter_chunks(self):
        """Reproduces Firm Knowledge Task 004 shattering failure and verifies Fix 4."""
        group_of = {
            "mA_1": "mA", "mA_2": "mA", "mA_3": "mA",
            "mB_1": "mB", "mB_2": "mB", "mB_3": "mB",
            "mC_1": "mC", "mC_2": "mC",
        }
        q1 = ["mA_1", "mA_2", "mA_3", "mB_1", "mB_2", "mB_3"]
        q2 = ["mC_1", "mC_2", "mB_1", "mB_2", "mB_3", "mA_1", "mA_2", "mA_3"]

        pilot = ContextPilot(use_gpu=False)
        reordered, _ = pilot.reorder(
            [q1, q2],
            group_of=group_of,
            intra_group_sort_key=lambda x: x,
        )
        for seq in reordered:
            # Verify every group's chunks appear in one contiguous block!
            seen_closed = set()
            prev_g = None
            for cid in seq:
                g = group_of[cid]
                if g != prev_g:
                    assert g not in seen_closed, f"Group {g} was shattered in {seq}"
                    if prev_g is not None:
                        seen_closed.add(prev_g)
                    prev_g = g
        # And both queries share a non-empty atomic-group prefix!
        assert reordered[0][:3] == reordered[1][:3]


# ---------------------------------------------------------------------------
# Fix 5: Prefix-Frozen ExactChunkDeduplicator + strict net-positive CDC gate
# ---------------------------------------------------------------------------


class TestExactChunkDeduplicatorAndNetPositiveCDC:
    def test_exact_chunk_dedup_first_verbatim_repeat_compact_ref(self):
        dedup = ExactChunkDeduplicator()
        assert dedup.enable_cdc is False

        body = "Section 4.2 Governing Law. " + ("This Agreement shall be governed. " * 20)
        out1, flag1 = dedup.process_chunk(
            body, chunk_id="doc1#c002", source_label="MSA.pdf", span_label="p.4", turn_idx=1
        )
        assert flag1 is False
        assert out1 == body

        out2, flag2 = dedup.process_chunk(
            body, chunk_id="doc1#c002", source_label="MSA.pdf", span_label="p.4", turn_idx=3
        )
        assert flag2 is True
        assert "ALREADY_READ" in out2
        assert "MSA.pdf" in out2
        assert "first_turn=1" in out2
        assert len(out2) < len(body)
        st = dedup.stats()
        assert st["chunks_deduped"] == 1
        assert st["cdc_blocks_deduped"] == 0
        assert st["chars_saved"] == len(body) - len(out2)

    def test_distinct_chunks_never_falsely_deduped_when_cdc_off(self):
        dedup = ExactChunkDeduplicator(enable_cdc=False)
        shared_para = "Standard boilerplate notice line for financial tables.\n" * 4
        c1 = "Table A (2024):\n" + shared_para + "Revenue: $10M\n"
        c2 = "Table B (2025):\n" + shared_para + "Revenue: $12M\n"
        out1, f1 = dedup.process_chunk(c1, chunk_id="f1#c0")
        out2, f2 = dedup.process_chunk(c2, chunk_id="f2#c0")
        assert f1 is False and f2 is False
        assert out2 == c2  # tables untouched!

    def test_strict_net_positive_cdc_blocks_tiny_fragmentation(self):
        short_block = "row_1 | 100 | 200 | 300\nrow_2 | 400 | 500 | 600\nrow_3 | 700 | 800 | 900"
        doc1 = short_block + "\n" + ("unique_a " * 30)
        doc2 = short_block + "\n" + ("unique_b " * 30)
        seen = {}
        res = DedupResult()
        _dedup_text(doc1, seen, 0, "read", res, min_block_chars=40, chunk_modulus=13, strict_net_positive=True)
        out = _dedup_text(doc2, seen, 1, "read", res, min_block_chars=40, chunk_modulus=13, strict_net_positive=True)
        # Because short_block < 450 chars, strict_net_positive refuses to fragment it
        assert out is None
        assert res.blocks_deduped == 0
