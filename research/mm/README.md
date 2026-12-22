# Multimodal reuse on manga (Track B)

Experiments on reusing prefill work across manga pages with a vision model:
page-level reuse (KV cache reuse when the same pages come back) and
region-level reuse (duplicate image tokens inside and across pages).

- **Model:** Qwen3.8-27B-FP8 served by vLLM (hybrid: 16 full-attention layers,
  48 linear-attention layers; one page is about 1,150 image tokens).
- **Data:** Re:Verse (Re:Zero manga, 308 pages, 11 chapters) and ChrOMIC.
  **Re:Verse is research-only and must not be redistributed** (credit Yen
  Press). No pages, captions, generated questions or figures are in this
  repository; the scripts read them from the GPU box (`/root/mm/data`).

## Results, in order

| Note | What it measures | Headline |
|---|---|---|
| `first-look-2026-11-23.md` | Model and datasets, first RAG reuse check | The model reads manga (71% on ChrOMIC 2-page MCQ); ChrOMIC has almost no page repeats, Re:Verse does |
| `reverse-2026-11-25.md` | Multi-page questions, page reuse with RAG, pixel duplication | 59 checked multi-page questions; RAG gets 0 to 1% cache reuse; about 29% of image tokens are pixel repeats, almost all layout |
| `related-papers-2026-11-25.md` | Related work (42 papers) | Position-independent reuse exists for images on full-attention models and for text on hybrid models, not both |
| `reader-a-isolation-2026-11-28.md` | Encoding each page without seeing the others (attention layers), plus CacheBlend-style repair | 50 to 28 of 59 right with no repair; 45 with half of each page recomputed |
| `distraction-2026-11-29.md` | Accuracy with N unneeded pages, by kind | 2 extra pages already cost 4 to 12 of about 51; neighbouring pages are nearly free |
| `neighbours-2026-12-07.md` | RAG that also fetches the pages next to each hit | Top 4 plus neighbours: 34 of 59 right (top 4: 19, top 12: 28, whole chapter: 31) |
| `page-groups-2026-12-08.md` | Fetching fixed groups of pages so prompts repeat and the cache reuses them | Top 2, groups of 6: 38% of tokens from cache (neighbours: 5%), 30% less prefill, 32 vs 34 right |
| `stress-groups-2026-12-08.md` | Page groups with chapters mixed and 8 requests at once | Reuse drops to 18% (mixed) and 11% (8 at once); still 13 to 16% less waiting, same accuracy; limit is cache size |
| `cpu-cache-2026-12-09.md` | Same stress test with a 28 GB vLLM CPU cache | Reuse back to 34% (mixed and 8 at once); 25 to 35% less waiting than neighbours |
| `group-search-2026-12-09.md` | Scoring whole 6-page groups instead of single pages (free check) | No real gain (at most 2 questions); captions lack the question's words |
| `model-search-2026-12-09.md` | The model picks pages from the chapter's captions (text only), mapped to groups | All evidence found 40 vs 29 (1 group), 54 vs 45 (2); 2 groups: 39 of 59 right, best yet; 1 group: same accuracy with 6 pages and faster |
| `crop-2026-12-09.md` | Cropping blank page borders before sending | 6% fewer image tokens, 3% less waiting, same accuracy; most blank space is inside the page |
| `block-size-2026-12-22.md` | Block sizes 6, 8, 10 on the GPU; scene blocks (no GPU) | Keep 6: bigger blocks find more evidence but answer no more questions and are slower; our usual cut was lucky (average reuse 27 to 31%) |
| `snapshots-2026-12-22.md` | Saving Reader B's summary every 3,328 or 6,656 tokens | Once per block (6,656) works: reuse 31% to 37%, same accuracy, wait only slightly shorter; saving twice as often gains nothing |

## Scripts

| Script | Role |
|---|---|
| `probe_model.py`, `reverse_probe.py`, `reverse_stats.py`, `fetch_chromic.py` | First checks and dataset download |
| `caption_pages.py`, `page_retriever.py` | Page captions and BM25 search over them |
| `make_questions.py`, `check_questions.py` | Generate multi-page questions and keep only those that need several pages (open answers, 0/1/2 judge) |
| `rag_reuse.py` | RAG vs whole-chapter sessions: cache reuse, prefill time, accuracy (`--nb`, `--block`, order `extend`) |
| `region_dups.py`, `pixel_dups.py` | Pixel-level duplicate tokens |
| `isolate_pages.py` | Attention layers see one page at a time (HF transformers, custom mask) |
| `repair_pages.py` | CacheBlend-style repair: swap isolated K/V back in for all but a share of each page's tokens |
| `distraction.py` | Evidence pages plus unneeded pages of four kinds |
| `neighbours.py` | Search hits plus their neighbouring pages, vs more hits |
| `stress_groups.py` | Page groups under a mixed-chapter stream and concurrency (simulation and real) |
| `group_search.py` | Group-level search, recall check without the GPU |
| `model_search.py` | Model-based page search over captions, recall and timing |
| `crop_pages.py` | Crop flat page borders; accuracy and speed vs uncropped |
| `block_search.py` | Score any block size, start or scene cut without a GPU |
| `block_runs.py` | GPU runs for block sizes, three starts each |
| `snapshot_probe.py` | Small test: what is reused when only the first block matches |
| `serve_snapshots.sh`, `warm_images.py` | Start vLLM with regular saves; load all page images after a restart |
| `scene_breaks.py` | Ask the model where scenes start in each chapter |

The scripts expect the box layout (`/root/mm/data`, vLLM on `localhost:8000`,
the vLLM venv at `/root/vllm`).
