# Fixed page groups: making RAG reuse the cache

**Date:** 2026-12-08
**Script:** `rag_reuse.py` with the new `--nb`, `--block` options and the
`extend` order (results on the box: `/root/mm/data/blocks_*.jsonl`, log
`/root/mm/blocks.log`)
**Why:** neighbour fetching (neighbours-2026-12-07.md) raised accuracy. The
question here is whether it also lets the cache reuse work across questions.

## Setup

Same sessions as reverse-2026-11-25.md: the 59 questions, grouped by chapter
into 11 sessions of up to 10 questions, asked one after another. Each
question's pages go in one prompt; vLLM reports how many prompt tokens came
from its cache. Same answer prompt and 0/1/2 judge (only 2 counts).

Ways to pick pages (BM25 search inside the chapter):

- **top K + neighbours:** each of the K best hits plus 1 page each side
- **top K, groups of B:** cut the chapter into fixed groups of B pages in a
  row (pages 1 to 6, 7 to 12, ...) and send every group that holds a hit. Two
  questions about the same scene then send exactly the same pages.

Page order: **extend** = if an earlier prompt's pages are all in this fetch,
start with them in exactly the same order, then add the new pages in reading
order. Otherwise plain reading order. This keeps the prompt start identical,
which is what the cache needs.

## Free check first (no GPU)

Simulated share of pages that the cache could reuse (an earlier prompt's whole
page list at the start of this one):

| Setting | Pages per question | Reusable |
|---|---|---|
| top 4 | 4 | 0% |
| top 12 | 12 | 0% |
| top 2 + neighbours | 5.5 | 4% |
| top 4 + neighbours | 10 | 2% |
| top 2, groups of 4 | 6.9 | 20% |
| top 2, groups of 6 | 9.9 | 37% |
| top 4, groups of 6 | 16.1 | 37% |

Neighbours alone barely help: the runs of pages still differ by a page or two
between questions, and one different page early in the prompt breaks the
match. Fixed groups fix that.

## Real run on the GPU

| Setting | Pages per question | From cache | Prefill time (59 questions) | Right (of 59) |
|---|---|---|---|---|
| top 4 + neighbours, reading order | 10.0 | 4% | 137 s | 31 |
| top 4 + neighbours, extend | 10.0 | 5% | 133 s | 34 |
| top 2, groups of 4, extend | 6.9 | 18% | 84 s | 27 |
| **top 2, groups of 6, extend** | **9.9** | **38%** | **94 s** | **32** |
| top 4, groups of 6, extend | 16.1 | 35% | 165 s | 35 |

The simulation predicted the real cache share well (37% vs 38%).

## What this says

1. **Fixed groups turn page overlap into real cache reuse.** Top 2 with groups
   of 6 sends the same number of pages as top 4 with neighbours, but 38% of
   its tokens come from the cache instead of 5%. Prefill time drops by about
   30% (94 s vs 133 s).
2. **Accuracy stays about the same** (32 vs 34, inside the noise of 3 or 4).
   Groups of 4 are too small: they miss more evidence (27 right).
3. **More pages still buy a little accuracy** (top 4, groups of 6: 35 right)
   but cost more time even with the cache.
4. **No model change was needed.** This works with plain prefix caching on
   the hybrid model, because the whole start of the prompt matches exactly.
   It is a way to choose and order pages, which is what ContextPilot does.

## Caveats

- Sessions are 10 questions about one chapter asked in a row, which suits
  caching. Mixed chapters or long gaps (cache evicted) would reuse less.
- One run per setting, 59 questions, noisy judge.
- Fixed groups can cut a scene in half; overlapping or scene-aware groups
  might do better.
- Prefill time is measured one request at a time and includes image encoding.
