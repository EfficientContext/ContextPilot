# Distraction curve: how much do unneeded pages hurt?

**Date:** 2026-11-29
**Script:** `distraction.py` (results on the box: `/root/mm/data/distraction.jsonl`,
baseline repeats in `distraction_baseline_repeats.json`)
**Why:** the "bigger pile" idea (EXPLAINER.md 3.7, idea 1) gets cache reuse by
keeping earlier pages in the prompt. The price is pages the question does not
need. This measures that price, by how many extra pages and by what kind.

## Setup

The 59 kept multi-page questions, on vLLM (thinking off, same answer prompt
and 0/1/2 judge, only 2 counts). Each question gets its evidence pages plus
N extra pages it does not need. Extras come first and the evidence last (the
bigger-pile shape). Kinds of extra page:

- **unrelated:** random pages from other chapters
- **far:** same chapter, at least 6 pages from every evidence page
- **near:** same chapter, the closest pages to the evidence (same scene)
- **lookalike:** same chapter, pages the search ranks highest for this
  question that are not evidence

## Results (right answers, of 59)

**Noise first:** with no extra pages, three identical runs gave 50, 52 and 51,
and 7 answers flipped between two of them. So a cell can move by about 3 or 4
questions by chance alone.

| Kind of extra page | 0 extra | 2 extra | 8 extra | 32 extra |
|---|---|---|---|---|
| unrelated | 50 to 52 | 38 | 37 | 35 |
| far | | 44 | 43 | 35 (only ~17 available) |
| near | | **46** | 36 | 33 (~26) |
| lookalike | | 41 | 37 | **29** (~26) |

Same 8 extra pages, but all pages in reading order (evidence somewhere inside)
instead of evidence last: unrelated 39, far 38, near 35, lookalike 39. No
clear difference from putting the evidence last.

## What this says

1. **Unneeded pages hurt, and the first few hurt most.** Two extra pages
   already cost about 4 to 12 questions; eight cost about 7 to 15; at 26 to 32
   the drop is about 17 to 23 (down to roughly half to 60% right).
2. **How many matters more than what kind**, with two exceptions. Pages right
   next to the evidence are nearly free in small numbers (46 with 2 extra,
   within noise of the baseline), probably because they are the same scene.
   Look-alike pages are the worst once there are many (29 with ~26 extra).
3. **Odd result:** 2 pages from another chapter (38) hurt more than 2 far pages
   from the same chapter (44). One guess: unrelated pages break the story, so
   the model tries to connect scenes that do not belong together. Not tested.
4. **For the bigger pile, this is a warning.** A pile that grows by a few pages
   per question would lose a quarter of the right answers within a few
   questions. The pile would need to stay very small, or be trimmed.
5. **For plain RAG, it is good news for one cheap fix:** fetching the
   neighbours of each search hit (option A in EXPLAINER.md section 7) adds
   "near" pages, which cost little accuracy, and most evidence sits 1 or 2
   pages from a hit.

## Caveats

- 59 questions and a noisy judge (some "lost" answers read as right to a
  person), so trust the big steps, not 2 or 3 question differences.
- Thinking is off. A model that reasons first might filter extra pages better.
- Only one ordering of extras per cell and one random draw for unrelated/far.
