"""Production verification suite for ContextPilot 1.0 (`contextpilot.v1`).

Covers:
  1. Config validation, fail-open resilience under injected faults,
     structured health reports & Prometheus exposition format.
  2. Type-aware StructuredUnitizer (JSON integrity, bound headers
     on Markdown & CSV tables, Python AST boundaries, legal clause trees).
  3. Bounded LRU + SQLite WAL durability across close/reopen,
     stale-version invalidation after edits, WAL compaction, 64-bit bounded
     fingerprint index (TTL + LRU caps), checksum-verified atomic snapshots.
  4. MCP Protocol Prefix Shield (canonical JSON, volatile-field
     scrubbing, cold MCP tool isolation with zero prefix drift).
  5. ConsistentHashRing minimal key movement under worker scaling,
     LPT subtree partitioning, Anthropic prefix-trie breakpoints, OpenAI
     Responses wire compilation, and empirical ModelPolicyProfile gating.
  6. Prefix-frozen append-only SessionMemoryManager, idempotent
     exact dedup, break-even phase compaction economics, and 8-thread
     concurrent stress testing.
  7. StreamingTraceAnalyzer O(W)-memory single-pass JSONL analytics.
"""

from __future__ import annotations

import ast
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import contextpilot as cp
from contextpilot.v1 import (
    ArtifactStoreConfig,
    BoundedFingerprintIndex,
    ConsistentHashRing,
    ContentKind,
    ContextPilotEngine,
    CP1Config,
    DispatchConfig,
    HealthStatus,
    IndexConfig,
    MCPProtocolShield,
    ModelPolicyProfile,
    PartitionStrategyRegistry,
    PolicyRegistry,
    PrefixTrieBreakpointPlanner,
    SessionMemoryConfig,
    SessionMemoryManager,
    ShieldConfig,
    StreamingTraceAnalyzer,
    StructuredUnitizer,
    UnitizerConfig,
    UnitizerRegistry,
    VersionedArtifactStore,
    WireCompilerRegistry,
    load_policy_registry_from_json,
)


# ---------------------------------------------------------------------------
# 1. Config validation & lazy zero-dependency import
# ---------------------------------------------------------------------------


def test_version_and_lazy_v1_exports():
    assert cp.__version__ == "1.0.0"
    assert cp.ContextPilotEngine is ContextPilotEngine
    assert cp.CP1Config is CP1Config


def test_config_rejects_unbounded_or_invalid_limits():
    with pytest.raises(ValueError):
        IndexConfig(max_entries=0)
    with pytest.raises(ValueError):
        IndexConfig(max_memory_bytes=1024)  # below 64 KiB floor
    with pytest.raises(ValueError):
        ArtifactStoreConfig(ttl_seconds=-1.0)
    with pytest.raises(ValueError):
        DispatchConfig(partition_strategy="")
    with pytest.raises(KeyError):
        PartitionStrategyRegistry.default().get("nonexistent_strategy")
    with pytest.raises(ValueError):
        ModelPolicyProfile(name="bad", provider="")
    with pytest.raises(KeyError):
        WireCompilerRegistry.default().get("nonexistent_wire")
    with pytest.raises(ValueError):
        CP1Config(latency_budget_ms=0)


# ---------------------------------------------------------------------------
# 2. Stage 1 — MCP Protocol Prefix Shield
# ---------------------------------------------------------------------------


def test_mcp_shield_prefix_stability_across_cold_tool_churn_and_noise():
    shield = MCPProtocolShield(
        ShieldConfig(core_tool_names=("read_file", "grep_search"))
    )

    core_read_a = {
        "type": "function",
        "function": {
            "description": "Read a file",
            "name": "read_file",
            "parameters": {"properties": {"path": {"type": "string"}}, "type": "object"},
        },
    }
    # Same tool with shuffled dict key order
    core_read_b = {
        "function": {
            "name": "read_file",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}},
            "description": "Read a file",
        },
        "type": "function",
    }
    core_grep = {
        "type": "function",
        "function": {"name": "grep_search", "description": "Search text"},
    }
    cold_1 = {
        "type": "function",
        "function": {"name": "mcp_jira_create_issue", "description": "Create Jira ticket"},
    }
    cold_2 = {
        "type": "function",
        "function": {"name": "mcp_slack_post", "description": "Post Slack message"},
    }

    r1 = shield.shield_request(
        system_prompt="Req 550e8400-e29b-41d4-a716-446655440000 at 2026-12-21T10:00:00Z. Be accurate.",
        tools=[core_grep, core_read_a, cold_1],
        prefix_metadata={"tenant": "legal", "request_id": "req-1", "timestamp": 111},
    )
    # Turn 2: different UUID, different timestamp, shuffled keys, extra cold MCP tool added
    r2 = shield.shield_request(
        system_prompt="Req 123e4567-e89b-12d3-a456-426614174000 at 2026-12-21T11:22:33Z. Be accurate.",
        tools=[core_read_b, cold_2, cold_1, core_grep],
        prefix_metadata={"request_id": "req-2", "tenant": "legal", "timestamp": 222},
    )

    assert r1.prefix_fingerprint == r2.prefix_fingerprint
    assert r1.canonical_system == r2.canonical_system
    assert r1.frozen_core_tools == r2.frozen_core_tools
    assert r1.stripped_volatile_fields == {"request_id": "req-1", "timestamp": 111}
    assert r2.cold_tool_count == 2
    assert any(t["function"]["name"] == "search_tools" for t in r2.frozen_core_tools)

    # On-demand cold tool lookup resolves deterministically
    found = shield.resolve_cold_tools(r2.cold_tool_catalog, "jira ticket")
    assert len(found) == 1
    assert found[0]["function"]["name"] == "mcp_jira_create_issue"


# ---------------------------------------------------------------------------
# 3. Stage 2 — Type-Aware Structured Unitizer
# ---------------------------------------------------------------------------


def test_unitizer_preserves_json_validity_table_headers_and_python_ast():
    unitizer = StructuredUnitizer(UnitizerConfig(max_unit_chars=320))

    # 3a. JSON array: every emitted unit must remain syntactically valid JSON
    records = [{"id": i, "clause": f"Limitation of liability section {i} " * 3} for i in range(12)]
    json_res = unitizer.unitize(json.dumps(records), source_uri="clauses.json")
    assert json_res.detected_kind == ContentKind.JSON
    assert len(json_res.units) >= 2
    reconstructed = []
    for u in json_res.units:
        parsed = json.loads(u.text)  # must NEVER raise JSONDecodeError
        assert isinstance(parsed, list)
        reconstructed.extend(parsed)
    assert len(reconstructed) == len(records)

    # 3b. Markdown table: EVERY emitted unit must carry the table header + separator
    md_rows = ["| Metric | FY2024 | FY2025 |", "| --- | ---: | ---: |"] + [
        f"| Revenue Segment {i:02d} | ${100 + i}M | ${120 + i}M |" for i in range(25)
    ]
    md_res = unitizer.unitize("\n".join(md_rows), source_uri="financials.md")
    assert md_res.detected_kind == ContentKind.MARKDOWN_TABLE
    assert len(md_res.units) >= 2
    for u in md_res.units:
        assert u.text.startswith("| Metric | FY2024 | FY2025 |\n| --- | ---: | ---: |")

    # 3c. CSV table: EVERY emitted unit must carry the CSV header
    csv_rows = ["contract_id,party,cap_usd,governing_law"] + [
        f"C-{i:03d},Acme Corp {i},{100000 * (i + 1)},Delaware" for i in range(25)
    ]
    csv_res = unitizer.unitize("\n".join(csv_rows), source_uri="schedule.csv")
    assert csv_res.detected_kind == ContentKind.CSV
    assert len(csv_res.units) >= 2
    for u in csv_res.units:
        assert u.text.splitlines()[0] == "contract_id,party,cap_usd,governing_law"

    # 3d. Python source code: EVERY emitted unit parses cleanly with ast.parse
    py_code = "\n\n".join(
        [
            f"def compute_metric_{i}(x: int) -> int:\n"
            f"    \"\"\"Docstring for metric {i} explaining business rule.\"\"\"\n"
            f"    total = x + {i}\n"
            f"    return total * 2\n"
            for i in range(10)
        ]
    )
    py_res = unitizer.unitize(py_code, source_uri="metrics.py")
    assert py_res.detected_kind == ContentKind.CODE_PYTHON
    assert len(py_res.units) >= 2
    for u in py_res.units:
        ast.parse(u.text)  # zero broken function bodies

    # 3e. Structured heading document: shares same group_id for downstream atomic grouping
    structured_doc = "\n\n".join(
        [
            f"## {i}. Confidentiality Obligation {i}\n"
            + ("The Receiving Party shall protect all Confidential Information. " * 6)
            for i in range(1, 7)
        ]
    )
    doc_res = unitizer.unitize(structured_doc, source_uri="msa_001.md", group_id="matter-42")
    assert doc_res.detected_kind == ContentKind.DOCUMENT
    assert all(u.group_id == "matter-42" for u in doc_res.units)


# ---------------------------------------------------------------------------
# 4. Stage 3 — SQLite WAL Artifact Store & Crash Recovery
# ---------------------------------------------------------------------------


def test_artifact_store_wal_durability_versioning_invalidation_and_slicing(tmp_path: Path):
    db_file = tmp_path / "artifacts.sqlite3"
    cfg = ArtifactStoreConfig(
        max_memory_bytes=64 * 1024,
        max_entries=3,
        ttl_seconds=3600.0,
        db_path=db_file,
    )
    store = VersionedArtifactStore(cfg)

    v1_body = "\n".join(f"line {i}: original clause text" for i in range(1, 51))
    r1 = store.put(session_id="s1", content=v1_body, resource_uri="contract.txt")
    assert r1.version == 1
    assert not r1.is_stale

    # Idempotent re-put of identical content returns the exact same record/version
    r1_dup = store.put(session_id="s1", content=v1_body, resource_uri="contract.txt")
    assert r1_dup.artifact_id == r1.artifact_id
    assert r1_dup.version == 1

    # Updating the resource creates v2 and atomically marks v1 stale
    v2_body = "\n".join(f"line {i}: AMENDED clause text" for i in range(1, 51))
    r2 = store.put(session_id="s1", content=v2_body, resource_uri="contract.txt")
    assert r2.version == 2
    assert not r2.is_stale

    old_slice = store.read_slice(r1.artifact_id, start_line=1, end_line=3)
    assert old_slice is not None
    assert old_slice.is_stale is True
    assert "STALE" in old_slice.warning

    # JSON path slicing
    j_rec = store.put(
        session_id="s1",
        content=json.dumps({"financials": {"quarters": [{"q": "Q1", "rev": 420}]}}),
        resource_uri="earnings.json",
        content_kind="json",
    )
    _, rev = store.read_json_path(j_rec.artifact_id, "financials.quarters.0.rev")
    assert rev == 420

    # Force LRU eviction from RAM by inserting extra artifacts (max_entries=3)
    for k in range(5):
        store.put(session_id="s1", content=f"payload-{k}" * 100, resource_uri=f"extra_{k}.txt")
    assert store.stats()["memory_entries"] <= 3
    assert store.stats()["evictions"] >= 1

    # Simulate process restart: close and reopen fresh instance pointing at same WAL DB
    store.close()
    reopened = VersionedArtifactStore(cfg)
    try:
        # Even evicted items are durably recovered from SQLite WAL!
        s_v2 = reopened.read_slice(r2.artifact_id, start_line=10, end_line=12)
        assert s_v2 is not None
        assert s_v2.is_stale is False
        assert "line 10: AMENDED clause text" in s_v2.content
        assert reopened.stats()["disk_entries"] >= 8

        # Explicit invalidation propagates to WAL
        n_inv = reopened.invalidate_resource("s1", "contract.txt")
        assert n_inv >= 1
        s_v2_after = reopened.read_slice(r2.artifact_id, start_line=1, end_line=2)
        assert s_v2_after is not None and s_v2_after.is_stale is True

        # Compaction purges stale records cleanly
        comp = reopened.compact(purge_stale=True)
        assert comp["removed_disk"] >= 2
    finally:
        reopened.close()


# ---------------------------------------------------------------------------
# 5. Stage 3 — Prefix-Frozen Session Memory & Break-Even Compaction
# ---------------------------------------------------------------------------


def test_session_memory_append_only_dedup_invalidation_and_breakeven_compaction():
    store = VersionedArtifactStore(ArtifactStoreConfig(max_memory_bytes=1024 * 1024))
    mem = SessionMemoryManager(
        store,
        SessionMemoryConfig(spill_threshold_chars=500, preview_chars=80),
    )

    small_doc = "Exhibit A: Liability cap is USD 5,000,000 for direct damages." * 4
    e1 = mem.ingest_tool_result("sess-1", tool_name="read_file", content=small_doc, resource_uri="exhibit_a.txt")
    assert not e1.deduped and not e1.spilled

    # Repeat unchanged read -> exact idempotent dedup pointer (append-only, earlier turn untouched)
    e2 = mem.ingest_tool_result("sess-1", tool_name="read_file", content=small_doc, resource_uri="exhibit_a.txt")
    assert e2.deduped is True
    assert "DEDUP_REF" in e2.rendered_text
    assert e2.rendered_chars < e2.original_chars

    # Edit/invalidate resource -> next read with same/new content MUST NOT dedup against stale read
    mem.invalidate_resource("sess-1", "exhibit_a.txt")
    e3 = mem.ingest_tool_result("sess-1", tool_name="read_file", content=small_doc, resource_uri="exhibit_a.txt")
    assert e3.deduped is False  # stale read was invalidated

    # Large tool output spills to VersionedArtifactStore
    big_table = "\n".join(f"row_{i},value_{i},notes_for_audit_{i}" for i in range(100))
    e4 = mem.ingest_tool_result("sess-1", tool_name="query_db", content=big_table, resource_uri="ledger.csv")
    assert e4.spilled is True and e4.artifact_id is not None
    assert e4.rendered_chars < len(big_table)

    # Break-even compaction math:
    # With 0 remaining turns, rewriting prefix has zero future savings -> MUST skip compaction!
    astra = ModelPolicyProfile(
        name="gpt-6.3-astra",
        input_uncached_per_m=8.0,
        cache_read_per_m=0.40,
        output_per_m=40.0,
    )
    dec_skip, _ = mem.compact_phase(
        "sess-1",
        phase_summary="Done.",
        remaining_turns=0,
        model_profile=astra,
    )
    assert dec_skip.should_compact is False
    assert dec_skip.reason == "rewrite_cost_exceeds_savings"

    # Add lots of exploration chatter and evaluate with many remaining turns -> break-even PASSES!
    for i in range(25):
        mem.ingest_tool_result(
            "sess-1",
            tool_name="grep",
            content=f"Unique intermediate search hit {i}: " + ("verbose trace detail " * 18),
        )
    dec_go, msgs = mem.compact_phase(
        "sess-1",
        phase_summary="Phase 1 complete: verified liability cap and ledger.",
        remaining_turns=80,
        model_profile=astra,
    )
    assert dec_go.should_compact is True
    assert dec_go.projected_savings_usd > dec_go.rewrite_cost_usd
    assert len(msgs) == 1
    assert "[PHASE_CHECKPOINT]" in msgs[0]["content"]
    assert e4.artifact_id in msgs[0]["content"]


# ---------------------------------------------------------------------------
# 6. Stage 4 — Bounded Fingerprint Index & Atomic Snapshots
# ---------------------------------------------------------------------------


def test_bounded_index_prefix_first_eviction_ttl_and_snapshot_integrity(tmp_path: Path):
    idx = BoundedFingerprintIndex(
        IndexConfig(
            max_entries=5,
            max_memory_bytes=256 * 1024,
            ttl_seconds=10.0,
            lock_prefix_roots=True,
        )
    )
    t0 = 1000.0
    # Seed entry A with prefix [10, 20, 30] and entry B with [99, 20, 30, 40]
    idx.search_and_insert([10, 20, 30], now=t0)
    idx.search_and_insert([99, 20, 30, 40], now=t0)

    # Query has [40, 30, 20, 10] — shares 3 items unordered with B (no root 99),
    # but shares root 10 + full prefix [10, 20, 30] with A! Prefix-first MUST pick A!
    res = idx.search_and_insert([40, 30, 20, 10], now=t0 + 1.0)
    assert res.matched_prefix_len == 3
    assert [([40, 30, 20, 10])[i] for i in res.reordered_indices][:3] == [10, 20, 30]

    # Enforce hard max_entries=5 bound
    for k in range(20):
        idx.search_and_insert([1000 + k, 2000 + k], now=t0 + 2.0)
    assert idx.stats()["entries"] <= 5
    assert idx.stats()["evictions"] >= 18

    # Snapshot round-trip + checksum tamper detection
    snap = tmp_path / "idx.json"
    idx.save_snapshot(snap)
    idx2 = BoundedFingerprintIndex(IndexConfig(max_entries=5, ttl_seconds=10.0))
    loaded = idx2.load_snapshot(snap, now=t0 + 3.0)
    assert loaded == 5

    # Tamper 1 byte -> checksum verification MUST reject corrupted snapshot
    raw = snap.read_text(encoding="utf-8")
    snap.write_text(raw.replace('"hits":0', '"hits":9', 1), encoding="utf-8")
    with pytest.raises(ValueError, match="checksum mismatch"):
        idx2.load_snapshot(snap, now=t0 + 3.0)

    # TTL expiration evicts stale entries automatically
    idx.search_and_insert([5555, 6666], now=t0 + 25.0)
    assert idx.stats()["entries"] == 1
    assert idx.stats()["ttl_expirations"] >= 5


# ---------------------------------------------------------------------------
# 7. Stage 5 — Consistent Hashing, Breakpoints & Model Policy Gate
# ---------------------------------------------------------------------------


def test_consistent_hash_ring_minimal_remapping_on_scale():
    ring4 = ConsistentHashRing(num_workers=4, vnodes_per_worker=64)
    ring5 = ConsistentHashRing(num_workers=5, vnodes_per_worker=64)
    keys = [f"root:{i}" for i in range(1000)]
    moved = sum(1 for k in keys if ring4.assign(k) != ring5.assign(k))
    # Ideal consistent hashing moves ~1/5 = 20% (allow generous band 10%..35%)
    assert 100 <= moved <= 350, f"Unexpected consistent-hash churn: {moved}/1000"


def test_anthropic_tree_breakpoints_and_flash_model_policy_bypass():
    # Anthropic prefix-trie breakpoint computation
    seqs = [
        [1, 2, 3, 4, 10],
        [1, 2, 3, 4, 11],
        [1, 2, 99, 88, 77],
    ]
    bps = PrefixTrieBreakpointPlanner.plan(seqs, max_breakpoints=3)
    # Item 0 & 1 branch at idx 1 ([1,2]) and deepen to idx 3 ([1,2,3,4])
    assert 3 in bps[0] and 1 in bps[0]
    assert 1 in bps[2] and 4 not in bps[2]  # never wastes write surcharge on unique tail

    # End-to-end Engine: custom policy with allow_chunk_reorder=False MUST bypass reordering,
    # while DeepSeek V4.1 Flash reorders via deepseek_chat without dangling `#1 > #2` hints.
    docs_batch = [
        ["unique_a", "shared_1", "shared_2"],
        ["unique_b", "shared_2", "shared_1"],
        ["unique_c", "shared_1", "shared_2"],
    ]
    queries = ["q1", "q2", "q3"]

    strict_profile = ModelPolicyProfile(
        name="strict-order-model",
        provider="deepseek_chat",
        allow_chunk_reorder=False,
    )
    cfg = CP1Config(custom_profiles=(strict_profile,))
    with ContextPilotEngine(cfg) as engine:
        bypass_res = engine.optimize_batch(docs_batch, queries, model="strict-order-model")
        assert bypass_res.policy_bypassed is True
        assert all(not it.was_reordered for b in bypass_res.buckets for it in b.items)

        flash_res = engine.optimize_batch(docs_batch, queries, model="deepseek-v4.1-flash")
        assert flash_res.policy_bypassed is False
        assert flash_res.schedule is not None
        assert flash_res.schedule.estimated_prefix_overlap == pytest.approx(4 / 9, abs=1e-3)
        flash_item = flash_res.buckets[0].items[0]
        assert flash_item.provider == "deepseek_chat"
        assert "Relevance order" not in flash_item.payload["messages"][-1]["content"]

        astra_res = engine.optimize_batch(docs_batch, queries, model="gpt-6.3-astra")
        assert astra_res.policy_bypassed is False
        assert astra_res.schedule is not None
        # Cold q0=0/3, q1=2/3, q2=2/3 -> exact optimal 4/9 = 0.4444
        assert astra_res.schedule.estimated_prefix_overlap == pytest.approx(4 / 9, abs=1e-3)
        # OpenAI Responses wire format carries developer items & prompt_cache_key
        first_item = astra_res.buckets[0].items[0]
        assert first_item.provider == "openai_responses"
        assert first_item.payload["input"][0]["role"] == "developer"
        assert "prompt_cache_key" in first_item.payload

        claude_res = engine.optimize_batch(docs_batch, queries, model="claude-sonnet-5")
        assert claude_res.policy_bypassed is False
        c_item = claude_res.buckets[0].items[0]
        assert c_item.provider == "anthropic_messages"
        assert len(c_item.cache_breakpoints) >= 1


# ---------------------------------------------------------------------------
# 8. Reliability: Fail-Open Fault Injection & Health / Prometheus
# ---------------------------------------------------------------------------


def test_engine_fail_open_resilience_and_observability(tmp_path: Path, monkeypatch):
    cfg = CP1Config.for_production(tmp_path / "state", num_workers=2)
    with ContextPilotEngine(cfg) as engine:
        # Inject an internal index failure -> fail_open=True MUST NOT crash caller
        def _boom(*args, **kwargs):
            raise RuntimeError("simulated transient index fault")

        monkeypatch.setattr(engine.index, "search_and_insert", _boom)
        res = engine.optimize_online(["doc1", "doc2"], "query?", model="gpt-6.3-astra")
        assert res.used_fail_open is True
        assert "simulated transient index fault" in res.fallback_reason
        assert res.compiled.payload["input"][0]["content"] == "doc1"
        assert res.compiled.payload["input"][1]["content"] == "doc2"

        # Health report reflects degraded state due to fallback & Prometheus format renders cleanly
        h = engine.health()
        assert h.status == HealthStatus.DEGRADED
        prom = engine.prometheus_metrics()
        assert "contextpilot_v1_fail_open_fallback_total 1" in prom


# ---------------------------------------------------------------------------
# 9. Concurrency Stress Test (8 threads, shared Engine + SQLite WAL)
# ---------------------------------------------------------------------------


def test_multithreaded_concurrency_stress(tmp_path: Path):
    cfg = CP1Config.for_production(tmp_path / "concurrent_state", num_workers=4)
    errors = []

    with ContextPilotEngine(cfg) as engine:
        def _worker(tid: int) -> None:
            try:
                for step in range(40):
                    docs = [f"shared_{(step % 5)}", f"shared_{(step + 1) % 5}", f"t{tid}_s{step}"]
                    r = engine.optimize_online(docs, f"Q {tid}-{step}", model="gpt-6.3-astra")
                    assert not r.used_fail_open

                    payload = f"thread={tid} step={step} " + ("financial data row\n" * 60)
                    entry = engine.ingest_tool_result(
                        f"sess-{tid}",
                        tool_name="read_report",
                        content=payload,
                        resource_uri=f"doc_{step % 4}.txt",
                    )
                    if entry.artifact_id:
                        sl = engine.read_artifact_slice(entry.artifact_id, 1, 5)
                        assert sl is not None
                    if step % 10 == 0:
                        engine.invalidate_resource(f"sess-{tid}", f"doc_{step % 4}.txt")
            except Exception as exc:
                errors.append(exc)

        with ThreadPoolExecutor(max_workers=8) as ex:
            futs = [ex.submit(_worker, t) for t in range(8)]
            for f in futs:
                f.result()

        assert not errors, f"Concurrency errors observed: {errors}"
        assert engine.health().status == HealthStatus.HEALTHY
        assert engine.metrics.get_counter("online_optimize_total") == 320


# ---------------------------------------------------------------------------
# 10. Bounded-Memory Single-Pass Streaming Trace Analyzer
# ---------------------------------------------------------------------------


def test_streaming_trace_analyzer_handles_large_stream_and_malformed_lines(tmp_path: Path):
    trace_file = tmp_path / "trace.jsonl"
    with open(trace_file, "w", encoding="utf-8") as fh:
        fh.write("{corrupt json line\n")
        for i in range(500):
            ev = {
                "session_id": f"s-{i % 10}",
                "chunks": ["c_root", f"c_sub_{i % 5}", f"c_leaf_{i}"],
                "tool_results": ["repeated_table_payload" * 10] if i % 2 == 0 else [],
                "prompt_tokens": 1000,
                "cached_tokens": 600 if i > 0 else 0,
            }
            fh.write(json.dumps(ev) + "\n")

    analyzer = StreamingTraceAnalyzer(window_size=32, max_tracked_sessions=64)
    report = analyzer.analyze_jsonl_file(trace_file)
    assert report.events_processed == 500
    assert report.malformed_lines == 1
    assert report.peak_window_size == 32
    assert report.window_prefix_overlap_rate > 0.50
    # Even indices hit 5 sessions (s-0,2,4,6,8): 250 reads - 5 first reads = 245 duplicates
    assert report.duplicate_tool_read_events == 245
    assert report.observed_cache_hit_rate > 0.59


# ---------------------------------------------------------------------------
# 11. Open/Closed Extensibility & Dependency Injection (Zero ad-hoc edits)
# ---------------------------------------------------------------------------


def test_pluggable_wire_compiler_splitter_partitioner_and_json_presets(tmp_path: Path):
    class CustomGeminiWireCompiler:
        @property
        def provider_name(self) -> str:
            return "gemini_context_cache"

        def plan_bucket_breakpoints(self, bucket_fp_sequences, *, max_breakpoints=0):
            return [() for _ in bucket_fp_sequences]

        def compile_request(
            self,
            *,
            reordered_docs,
            original_docs,
            query,
            model_name,
            system_instruction=None,
            tools=None,
            cache_key=None,
            cache_breakpoints=(),
            include_relevance_hint="if_reordered",
        ):
            return {
                "model": model_name,
                "cached_content_key": cache_key,
                "contents": list(reordered_docs) + [query],
            }, (list(reordered_docs) != list(original_docs))

    class CustomSqlSplitter:
        @property
        def kind_name(self) -> str:
            return "sql"

        def can_handle(self, text: str, source_uri: str = "") -> bool:
            return source_uri.lower().endswith(".sql") or text.strip().upper().startswith("SELECT ")

        def split(self, text: str, max_chars: int):
            stmts = [s.strip() + ";" for s in text.split(";") if s.strip()]
            return [("", s) for s in stmts]

    class SingleQueuePartitioner:
        @property
        def strategy_name(self) -> str:
            return "single_serial"

        def assign_key(self, key, *, num_workers: int) -> int:
            return 7  # Custom online routing proves zero hardcoded ring bypass

        def assign_subtrees(self, subtrees, root_fingerprints, *, num_workers, base_cache_key=None):
            merged = [idx for st in subtrees for idx in st]
            return [{
                "worker_id": 0,
                "prompt_cache_key": f"{base_cache_key}-serial" if base_cache_key else None,
                "indices": merged,
                "subtree_roots": list(root_fingerprints),
            }] if merged else []

    wire_reg = WireCompilerRegistry.default()
    wire_reg.register(CustomGeminiWireCompiler())

    part_reg = PartitionStrategyRegistry.default()
    part_reg.register(SingleQueuePartitioner())

    unit_reg = UnitizerRegistry.default()
    unit_reg.register(CustomSqlSplitter(), prepend=True)

    # Load model preset cleanly from external JSON config (zero core edits)
    preset_file = tmp_path / "models.json"
    preset_file.write_text(
        json.dumps([{"name": "gemini-3-pro", "provider": "gemini_context_cache"}]),
        encoding="utf-8",
    )
    pol_reg = load_policy_registry_from_json(preset_file, include_defaults=False)

    with ContextPilotEngine(
        CP1Config(dispatch=DispatchConfig(partition_strategy="single_serial", base_cache_key="gem")),
        policy_registry=pol_reg,
        wire_registry=wire_reg,
        partition_registry=part_reg,
        unitizer_registry=unit_reg,
    ) as engine:
        u_res = engine.unitize("SELECT * FROM clauses; SELECT * FROM parties;", source_uri="q.sql")
        assert u_res.detected_kind == "sql"
        assert len(u_res.units) == 2

        # Online routing MUST delegate to SingleQueuePartitioner.assign_key -> "gem-w7"
        online_res = engine.optimize_online(["c1", "c2"], "q_online", model="gemini-3-pro")
        assert online_res.compiled.payload["cached_content_key"] == "gem-w7"

        b_res = engine.optimize_batch(
            [["c1", "c2"], ["c2", "c1"]],
            ["q1", "q2"],
            model="gemini-3-pro",
        )
        assert len(b_res.buckets) == 1
        assert b_res.buckets[0].prompt_cache_key == "gem-serial"
        assert b_res.buckets[0].items[0].provider == "gemini_context_cache"
        assert "cached_content_key" in b_res.buckets[0].items[0].payload


def test_openai_chat_compiler_never_emits_dangling_ordinal_hints():
    """Flat single-message chat completions must not emit unanchored `#1 > #2` hints."""
    from contextpilot.v1.dispatch.wire import OpenAIChatCompiler

    compiler = OpenAIChatCompiler("deepseek_chat")
    orig = ["=== [CHUNK c001] === alpha", "=== [CHUNK c002] === beta"]
    reord = [orig[1], orig[0]]

    # Default if_reordered on unnumbered docs MUST suppress dangling `#2 > #1`
    payload, was_reordered = compiler.compile_request(
        reordered_docs=reord,
        original_docs=orig,
        query="Extract clause",
        model_name="deepseek-v4-pro",
        include_relevance_hint="if_reordered",
    )
    assert was_reordered is True
    user_text = payload["messages"][-1]["content"]
    assert "Relevance order" not in user_text
    assert user_text.endswith("Question: Extract clause")

    # Explicit "always" MUST attach prefix-stable [#1]/[#2] anchors so hints resolve
    payload_a, _ = compiler.compile_request(
        reordered_docs=reord,
        original_docs=orig,
        query="Q1",
        model_name="deepseek-v4-pro",
        include_relevance_hint="always",
    )
    payload_b, _ = compiler.compile_request(
        reordered_docs=[orig[1], "=== [CHUNK c003] === gamma"],
        original_docs=["=== [CHUNK c003] === gamma", orig[1]],
        query="Q2",
        model_name="deepseek-v4-pro",
        include_relevance_hint="always",
    )
    txt_a = payload_a["messages"][-1]["content"]
    txt_b = payload_b["messages"][-1]["content"]
    assert "[#1]\n=== [CHUNK c002] === beta" in txt_a
    assert "Relevance order (1-based): #2 > #1" in txt_a
    # Shared prefix through [#1] stays byte-identical across queries
    prefix = "[#1]\n=== [CHUNK c002] === beta\n\n"
    assert txt_a.startswith(prefix) and txt_b.startswith(prefix)

    # anchored_if_reordered MUST keep [#1] anchors on unreordered queries too so
    # reordered and unreordered siblings still share a byte-identical prefix
    p_unreord, wr_u = compiler.compile_request(
        reordered_docs=orig,
        original_docs=orig,
        query="Q_unreord",
        model_name="deepseek-v4.1-flash",
        include_relevance_hint="anchored_if_reordered",
    )
    p_reord, wr_r = compiler.compile_request(
        reordered_docs=[orig[0], "=== [CHUNK c003] === gamma"],
        original_docs=["=== [CHUNK c003] === gamma", orig[0]],
        query="Q_reord",
        model_name="deepseek-v4.1-flash",
        include_relevance_hint="anchored_if_reordered",
    )
    assert wr_u is False and wr_r is True
    tu = p_unreord["messages"][-1]["content"]
    tr = p_reord["messages"][-1]["content"]
    assert "Relevance order" not in tu
    assert "Relevance order (1-based): #2 > #1" in tr
    assert tu.startswith("[#1]\n=== [CHUNK c001] === alpha\n\n")
    assert tr.startswith("[#1]\n=== [CHUNK c001] === alpha\n\n")


def test_smallest_child_first_dfs_dominates_on_lazy_lcp_caches():
    """Smallest-branch-first DFS preserves Radix hit rate and boosts lazy-LCP caches."""
    # Batch with shared trunk (A,B), shallow singleton fork (A,B,X,Y), and deep sibling group (A,B,C,D + Z_i)
    batch = [
        ["A", "B", "C", "D", "Z1"],
        ["A", "B", "C", "D", "Z2"],
        ["A", "B", "C", "D", "Z3"],
        ["A", "B", "C", "D", "Z4"],
        ["A", "B", "X", "Y", "W1"],
    ]
    idx = BoundedFingerprintIndex(IndexConfig())
    fps = [[idx.fingerprint_str(c) for c in row] for row in batch]
    res = idx.reorder_and_schedule_batch(fps)

    # Shallow singleton fork (index 4) MUST run BEFORE the 4-query deep branch (0..3)
    assert res.scheduled_order[0] == 4

    # Verify lazy-LCP-checkpoint hit count beats largest-first order
    def _lazy_lcp_hits(order):
        seqs = [tuple(res.reordered_indices_per_context[i]) for i in order]
        fp_seqs = [tuple(fps[i][p] for p in res.reordered_indices_per_context[i]) for i in order]
        checkpoints = set()
        seen = []
        hits = 0
        for s in fp_seqs:
            best = 0
            for k in range(len(s), 0, -1):
                if s[:k] in checkpoints:
                    best = k
                    break
            hits += best
            lcp = 0
            for prev in seen:
                k = 0
                for a, b in zip(prev, s):
                    if a == b:
                        k += 1
                    else:
                        break
                if k > lcp:
                    lcp = k
            checkpoints.add(s)
            if lcp > 0:
                checkpoints.add(s[:lcp])
            seen.append(s)
        return hits

    small_first_hits = _lazy_lcp_hits(res.scheduled_order)
    large_first_hits = _lazy_lcp_hits(list(reversed(res.scheduled_order)))
    assert small_first_hits > large_first_hits


def test_generic_recursive_boundary_splitter_zero_mid_word_and_passthrough():
    """Core unitizer splits arbitrary prose without domain regexes and supports passthrough."""
    from contextpilot.v1 import recursive_boundary_spans

    # Space-collapsed English prose (no Markdown headings, decimals like 10.4, long clauses)
    en_prose = (
        "1. DEFINITIONS AND INTERPRETATION. The parties agree to these terms, including Inc. and Ltd. entities. "
        "1.1 Confidentiality means all non-public technical specifications and commercial agreements provided herein. "
        "1.2 Authorised Persons include employees and advisors bound by written obligations under version 10.4. "
        "2. LIMITATION OF LIABILITY. Neither party shall be liable for indirect or consequential damages arising hereunder. "
        "2.1 Each party shall indemnify the other against third-party intellectual property infringement claims. "
        "3. GOVERNING LAW. This agreement shall be governed by and construed in accordance with applicable law."
    )
    unitizer = StructuredUnitizer(UnitizerConfig(max_unit_chars=260))
    res = unitizer.unitize(en_prose, source_uri="unstructured_010.txt")
    assert res.detected_kind == ContentKind.PLAIN
    assert len(res.units) >= 2

    # Verify exact spans reconstruct the full text with ZERO mid-word cuts
    spans = recursive_boundary_spans(en_prose, max_chars=260)
    assert "".join(en_prose[s:e] for s, e in spans) == en_prose
    for s, e in spans[:-1]:
        assert not (en_prose[e - 1].isalnum() and en_prose[e].isalnum()), (
            f"Mid-word split at {e}: ...{en_prose[e-10:e]}|{en_prose[e:e+10]}..."
        )
    # Decimals (10.4) have no trailing space, so '. ' separator never splits them
    assert any("10.4" in u.text for u in res.units)

    # CJK prose with no spaces splits cleanly on CJK sentence/clause punctuation
    cjk_prose = (
        "第一段介绍了系统的整体架构设计与缓存复用机制，强调前缀稳定性的重要性。"
        "第二段说明了在不同推理后端下前缀索引如何保持低延迟与有界内存占用。"
        "第三段给出了批量调度与在线路由的统一接口约束，确保各模块可以独立替换。"
    )
    cjk_res = unitizer.unitize(cjk_prose, source_uri="spec_zh.txt", max_unit_chars=45)
    assert cjk_res.detected_kind == ContentKind.PLAIN
    assert len(cjk_res.units) >= 3
    for u in cjk_res.units:
        assert u.text[-1] in "。，；！？"

    # PassthroughSplitter preserves whole document verbatim regardless of max_unit_chars
    pt_res = unitizer.unitize(
        en_prose,
        source_uri="whole_doc.txt",
        content_kind=ContentKind.PASSTHROUGH,
        max_unit_chars=100,
    )
    assert pt_res.detected_kind == ContentKind.PASSTHROUGH
    assert len(pt_res.units) == 1
    assert pt_res.units[0].text == en_prose
