# Group search: scoring whole page groups

**Date:** 2026-12-09
**Script:** `group_search.py` (free check, no GPU)
**Why:** search is now the biggest accuracy loss (51 of 59 right with the
evidence pages, about 33 with search). Since we already send fixed groups of
6 pages, maybe scoring each group as one unit finds the evidence more often
than scoring single pages.

## Setup

Same 59 questions, BM25 over page captions plus character labels, fixed groups
of 6 pages per chapter. Each method returns the G best groups of the
question's chapter, so all send about the same pages:

- **page:** score pages, take their groups in rank order (what we do now)
- **bm25:** BM25 over each group's captions joined into one text
- **sum:** group score = sum of its pages' scores
- **top2:** group score = sum of its two best pages' scores

## Results (questions with all evidence fetched, of 59)

| Method | 1 group (6 pages) | 2 groups (12) | 3 groups (17) |
|---|---|---|---|
| page | 29 | 43 | 50 |
| bm25 | 28 | 43 | 52 |
| sum | 26 | 42 | 47 |
| top2 | 29 | 45 | 52 |
| best possible | 43 | 59 | 59 |

43 questions have all their evidence inside one group, 16 need two.

## What this says

1. **Scoring groups instead of pages changes almost nothing** (at most 2
   questions, inside the noise). Not worth a GPU run.
2. **The problem is the words, not the unit.** Chapters have only 3 to 7
   groups. For the 14 one-group questions that search misses with one group,
   the right group ranks 2nd to 4th: the captions just do not contain the
   words the question uses, so word matching cannot tell the groups apart.
3. **So better search needs meaning, not word counts:** for example let the
   model itself pick the groups from their captions (a text-only call,
   cheap), or embed captions and questions.
