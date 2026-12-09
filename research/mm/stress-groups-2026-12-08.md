# Stress test for fixed page groups

**Date:** 2026-12-08
**Script:** `stress_groups.py` (results on the box:
`/root/mm/data/stress_<pick>_c<concurrency>.jsonl`, log `/root/mm/stress.log`)
**Why:** fixed groups of 6 pages gave 38% cache reuse (page-groups-2026-12-08.md),
but in an easy setup: 10 questions about one chapter in a row, one at a time.
This checks a harder one.

## Setup

All 59 questions in one shuffled stream that mixes the 11 chapters, so a
question's "scene mates" can be far back and pushed out of the cache (vLLM
has room for about 177k tokens, about 15 prompts). Each request is streamed;
we record cached tokens and the wait until the first answer word (TTFT, which
is mostly prefill). Same answer prompt and 0/1/2 judge.

- **nb1:** top 4 hits + 1 page each side (no groups)
- **g6:** top 2 hits, fixed groups of 6 pages
- **h6:** top 2 hits, overlapping groups of 6 (a window every 3 pages, each
  hit takes the one it sits most centrally in), to cut scenes less often
- **1 at a time** or **8 at once** (several users; a request can arrive before
  the one it would reuse is finished)

Page order is always "extend" (start with an earlier prompt's exact pages).

## Results (59 questions, mixed chapters)

| Pick | At once | From cache | Avg wait for first word | Right (of 59) |
|---|---|---|---|---|
| nb1 | 1 | 0% | 2.56 s | 32 |
| **g6** | 1 | **18%** | **2.14 s** | 34 |
| h6 | 1 | 5% | 2.51 s | 30 |
| nb1 | 8 | 0% | 8.20 s | 33 |
| **g6** | 8 | **11%** | **7.13 s** | 31 |

For reference, the easy setup (chapters in order) gave g6 38%.

When a g6 prompt did reuse the cache (12 of 59 prompts, 1 at a time), its
first word came after 0.61 s instead of 2.53 s, about 4 times faster.

The free simulation predicted the mixed result (18% with a 177k-token cache).

## What this says

1. **Mixing chapters halves the reuse** (38% to 18%), because the cache is
   small and forgets a scene before the next question about it arrives. Still
   about 16% less waiting than neighbours, with the same accuracy.
2. **Many users at once lower it again** (11%, 13% less waiting), because a
   request often arrives before the one it would reuse has finished.
3. **Overlapping groups are a dead end:** they repeat less (5%) and did not win
   back accuracy (30). Fixed groups stay.
4. **Accuracy does not depend on the pick** here: 30 to 34 everywhere, inside
   the noise.
5. **The limit is now cache size and timing, not page choice.** The page lists
   repeat 35% of the time even when mixed (unlimited-cache simulation), but
   the cache only keeps about 15 prompts. Ways to close that gap: a bigger
   cache (vLLM can keep KV in CPU memory; the box has about 500 GB of RAM), or
   holding back a request briefly when a scene mate is still running.

## Caveats

- One run per setting, 59 questions, noisy judge.
- vLLM also caches image-encoder output across runs (not tied to the run tag),
  which could make later runs a little faster. The "not reused" wait is the
  same in nb1 and g6 (about 2.55 s), so the effect looks small.
- The 8-at-once runs send the whole stream as fast as possible: a burst, not
  real user arrival times.
