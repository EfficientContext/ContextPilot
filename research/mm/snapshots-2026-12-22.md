# Saving Reader B's summary once per page block

**Date:** 2026-12-22
**Scripts:** `snapshot_probe.py` (small A B / A C test), `block_runs.py --size 6 --order shared`
(full runs), `serve_snapshots.sh` (server start), `warm_images.py` (load page images after a restart)
**Why:** with 2 blocks per question, many prompts share only their first block
with an earlier one. Reader B keeps one running summary, so that first block is
reusable only if the summary was saved exactly there.

## What vLLM 0.34 does

- **Default** (`--prefix-cache-retention-interval 0`): saves the summary near the
  end of each prompt, and at the point where a prompt is seen to split off from
  an earlier one. So a shared start is reused from the **third** prompt on, not
  the second. (Earlier we said "only at the end of each request". That was
  incomplete.)
- **A positive interval** also saves every N tokens (N a multiple of 832).
- Summaries are only written where a reading step ends, so we set the step size
  (`--max-num-batched-tokens`) to the same N. No vLLM code was changed.

N = 6,656 fits just inside the smallest block of 6 pages (6,763 tokens). Another
page size or block size needs another N.

## Small test (tokens reused, about 13,844 sent)

| Prompt | Default | Every 3,328 | Every 6,656 |
|---|---|---|---|
| A B, first time | 0 | 0 | 0 |
| **A C** | **0** | **6,656** | **6,656** |
| A D | 6,656 | 6,656 | 6,656 |
| A B again | 13,312 | 13,312 | 13,312 |
| C A | 0 | 0 | 0 |

The last row is the limit that remains: a block counts only at the front.

## Full runs

59 questions, model search, 2 blocks of 6, block starts 0, 2 and 4, one at a
time, 28 GB CPU cache. All three columns send the same pages in the same order
(blocks ordered to share the longest start with an earlier prompt).

| Average of 3 starts | Default | Every 3,328 | Every 6,656 |
|---|---|---|---|
| **Reused** | 31% (35, 31, 27) | 30% (36, 29, 25) | **37%** (42, 37, 32) |
| Wait (TTFT) | 2.13 s | 2.18 s | 2.04 s |
| Right (of 59) | 41.0 | 39.0 | 40.3 |

Every 6,656 against default, paired by question (95% range):

- reuse: **+846 tokens per question** (+277 to +1,420), a clear gain
- wait: -0.10 s (-0.20 to +0.02), small and not certain
- right: -0.7 (-2.3 to +1.0), no difference seen

## Why every 3,328 did not help

How often a possible match was really reused (3 starts together):

| Match | Default | Every 3,328 | Every 6,656 |
|---|---|---|---|
| Whole pile, up to 20 questions back | 29/29 | 29/29 | 29/29 |
| Whole pile, more than 20 back | 22/28 | **9/28** | 20/28 |
| First block only, up to 20 back | **6/24** | 24/24 | 23/24 |
| First block only, more than 20 back | 1/15 | 4/15 | 11/15 |

Both intervals fix the shared first block. But saving twice as often loses the
older piles. The likely reason is that each saved summary takes cache space, so
old ones are pushed out sooner. We did not watch evictions directly.

## What it means

- Use **one save per block**, not more.
- The free check puts the ceiling for reusing any shared start at about 44%
  (unlimited cache), and at about 61% if a page could be reused in any position.
  Going past 44% needs position-independent reuse.

## Limits

- One run per start, one question at a time. Not tested with 8 at once, where a
  different reading step size could also change speed.
- Same 59 model-written, model-graded questions as before.
