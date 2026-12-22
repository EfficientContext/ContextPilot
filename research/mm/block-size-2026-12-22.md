# Which block size, and do scene blocks help?

**Date:** 2026-12-22
**Scripts:** `block_runs.py` (the GPU runs), `block_search.py` (scores any way of cutting a chapter, no GPU),
`scene_breaks.py` (asks the model where scenes start; output on the box and in
the local backup: `data/scene_breaks.json`)
**Why:** page groups use blocks of 6, but only 4 and 6 were ever tried
(page-groups-2026-12-08.md).

## Setup

Same 59 questions, mixed-chapter stream, unlimited cache. For each way of
cutting: how many questions have all evidence inside the blocks we would send
(**found**), pages sent, and the share of pages that repeat an earlier prompt's
start (**reuse**). Findings 1 to 3 are this free check, with no answers
generated. The GPU runs follow.

**Why shifts:** the questions were written from windows of 8 pages starting
every 4 pages, so where the blocks start matters. Every size is scored at every
possible start (first block shorter) and averaged.

## Finding 1: our blocks of 6 were a lucky cut

Fixed blocks of 6, by where the first block ends:

| | Start at page 1 (what we used) | Average of all 6 starts | Range |
|---|---|---|---|
| Evidence in one block | 43 | 35.7 | |
| Found, word search top 2 | 41 | 36.2 | 35 to 41 |
| Found, model search, 2 blocks | 54 | 49.2 | 43 to 54 |
| Reuse, word search top 2 | 35% | 27% | 24 to 35% |
| Reuse, model search, 2 blocks | 37% | 31% | 29 to 37% |

The cut we used is the best of the six on all of these. The measured GPU
numbers are real, but on a new book expect somewhat less: about 27 to 31%
reuse instead of 34 to 38%. Neighbour fetching (0 to 5%) is still far behind,
so the main result stands.

## Finding 2: bigger blocks find more, for the same new reading

Model search, 2 blocks, averaged over all starts. "New" = pages sent that the
cache does not already hold.

| Block size | Found | Pages sent | Reuse | New pages to read |
|---|---|---|---|---|
| 4 | 43.5 | 7.8 | 21% | 6.2 |
| 6 | 49.2 | 11.4 | 31% | 7.8 |
| 8 | 52.6 | 14.7 | 43% | 8.3 |
| 10 | 54.8 | 17.8 | 55% | 8.0 |
| 12 | 56.4 | 20.5 | 63% | 7.6 |

From 6 pages up, new reading stays about flat, because bigger blocks repeat
more. The price is unneeded pages in the prompt, which hurt accuracy
(distraction-2026-11-29.md). Only a GPU run can settle that trade.

## Finding 3: scene blocks help a little

The model wrote an outline of each chapter (one text-only call, 17 seconds for
all chapters and both prompts). Scenes were kept between 4 and 8 pages by
joining short ones and splitting long ones.

| Cut (model search, 2 blocks) | Found | Pages sent | Reuse |
|---|---|---|---|
| Fixed 6, average start | 49.2 | 11.4 | 31% |
| Fixed 6, start at page 1 (lucky) | 54 | 11.6 | 37% |
| **Scene blocks, 4 to 8 pages** | **52** | **10.9** | 30% |
| Same block lengths, random order | 47.8 (42 to 52) | 11.0 | 28% |

- Cutting at scenes finds about 4 more questions than the same lengths cut at
  random places, and about 3 more than average fixed blocks, with slightly
  fewer pages. Both prompts gave 52.
- The gain is small: random cuts reached 52 at best too. With looser limits
  (5 to 10 pages) it mostly disappears.
- It does not beat the lucky cut we already use on this book. Its value would
  be on new books, where nobody knows which start is lucky.

## GPU runs: does accuracy hold with bigger blocks?

`block_runs.py`: model search, best 2 blocks, mixed stream, one request at a
time, 28 GB CPU cache. Sizes 6, 8 and 10 at three starts each, chosen before
any answer was seen, sizes interleaved. Wait excludes the search call (0.46 s).

| Size | First block | Pages | Found | From cache | Wait for first word | Right (of 59) |
|---|---|---|---|---|---|---|
| 6 | full | 11.6 | 54 | 32% | 2.52 s | 41 |
| 6 | 2 pages | 11.6 | 50 | 30% | 2.19 s | 40 |
| 6 | 4 pages | 11.2 | 43 | 26% | 2.25 s | 36 |
| 8 | full | 15.2 | 53 | 39% | 2.59 s | 42 |
| 8 | 3 pages | 14.8 | 51 | 42% | 2.38 s | 36 |
| 8 | 5 pages | 14.1 | 53 | 23% | 2.92 s | 41 |
| 10 | full | 19.0 | 55 | 51% | 2.72 s | 41 |
| 10 | 3 pages | 17.3 | 54 | 37% | 3.08 s | 38 |
| 10 | 7 pages | 17.6 | 57 | 45% | 2.74 s | 38 |

| Size, mean of 3 starts | Found | Right if found | **Right** | From cache | **Wait** |
|---|---|---|---|---|---|
| **6** | 49.0 | 78% | **39.0** | 29% | **2.32 s** |
| 8 | 52.3 | 75% | 39.7 | 35% | 2.63 s |
| 10 | 55.3 | 70% | 39.0 | 44% | 2.85 s |

Paired over the 59 questions (95% range): size 8 vs 6 is +0.7 right (-2.3 to
+3.7) and +0.31 s (-0.09 to +0.63). Size 10 vs 6 is 0.0 right (-4.3 to +4.0)
and +0.53 s (+0.09 to +0.95).

**Less reuse than predicted** (29, 35, 44% against 33, 43, 54% for these
starts). In 30 of 224 cases where an earlier prompt matched, nothing came from
the cache. Those matches were typically 30 to 50 questions back (the ones that
worked: about 12), so the notes were probably evicted. Bigger blocks lose more
because their prompts take more room.

## What this says

1. **Keep blocks of 6.** Bigger blocks fetch more of the evidence but answer
   no more questions, and size 10 makes people wait about half a second longer.
2. **More evidence and more distraction cancel out.** Size 10 finds the pages
   for 6 more questions than size 6, but is right less often when it has them
   (70% vs 78%). Picking pages better beats sending more pages.
3. **The 39 of 59 for model search holds up** over three starts (41, 40, 36).
4. **On an average start, reuse with model search is about 29%, not 32 to 38%.**
5. Do not switch to scene blocks on this evidence: a small gain in evidence
   found, an extra model call, and more evidence did not mean more right
   answers here.
6. Average over starts when comparing block sizes.

## Caveats

- Scene blocks were not run on the GPU.
- The first run (size 6, full block) may have waited longer because no page
  images were cached yet: the same setup took 2.11 s on 2026-12-09.
- One run per start. The 95% ranges cover question choice, and still allow a
  difference of a few questions either way.
- 59 questions, written by the same model that did the search and the scenes.
- Six min/max settings were tried for scene blocks; 4 to 8 was not chosen in
  advance.
- The free check assumes an unlimited cache.
- Asking only for scene start pages failed: the model listed nearly every page.
