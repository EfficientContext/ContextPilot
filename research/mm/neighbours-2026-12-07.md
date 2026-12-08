# Neighbour fetching for RAG

**Date:** 2026-12-07 (new GPU box)
**Script:** `neighbours.py` (results on the box: `/root/mm/data/neighbours.jsonl`)
**Why:** plain top-4 search found all the evidence for only 20 of 59
questions, and most evidence sits 1 or 2 pages from a hit. The distraction
test showed that pages next to the evidence cost little accuracy. So: fetch
each search hit plus the pages around it.

## Setup

The 59 kept multi-page questions, on vLLM (thinking off, same answer prompt
and 0/1/2 judge, only 2 counts). Search is BM25 over page captions inside the
question's chapter. Pages always go in reading order.

- **topK:** the K best hits
- **topK+nbW:** the K best hits plus every page within W pages of a hit
- **evidence:** only the pages that hold the answer (upper bound)
- **chapter:** every page of the chapter

## Results (of 59)

| How pages are picked | Pages sent (avg) | All evidence fetched | Right answers |
|---|---|---|---|
| evidence only | 2.2 | 59 | 51 |
| top 2 | 2.0 | 9 | 16 |
| top 4 | 4.0 | 20 | 19 |
| top 8 | 8.0 | 32 | 27 |
| top 12 | 12.0 | 41 | 28 |
| **top 2 + 1 neighbour each side** | **5.5** | 29 | **29** |
| **top 4 + 1 neighbour each side** | **10.0** | 39 | **34** |
| top 2 + 2 neighbours each side | 8.6 | 36 | 30 |
| whole chapter | 29.1 | 59 | 31 |

Head to head on the same questions (answers right in one and not the other):

- top 4 + neighbours vs top 4: 18 vs 3. Clearly better, but it sends more pages.
- top 4 + neighbours vs top 12 (about the same page count): 10 vs 4.
  Probably better, but too few flips to be sure.
- top 2 + neighbours vs top 8: 12 vs 10. About the same, with fewer pages.

Run-to-run noise is about 3 or 4 questions, so trust only the bigger gaps.

## What this says

1. **Neighbours are a better use of pages than more search hits.** Top 2 plus
   neighbours (5.5 pages) does as well as top 8 or top 12. Top 4 plus
   neighbours (10 pages) is the best of all the RAG settings.
2. **It even beats the whole chapter** (34 vs 31 right, with a third of the
   pages), because the whole chapter brings in many unneeded pages.
3. **It is still far from the ceiling** (34 vs 51). The main gap is still
   search: 20 of 59 questions miss at least one evidence page. When all the
   evidence is there, top 4 plus neighbours gets 31 of 39 right.
4. **For reuse:** neighbour sets are runs of pages in a row, so two questions
   about the same scene now fetch overlapping blocks. That could make page
   sets repeat more, which is what prefix caching needs. Not measured here.

## Caveats

- 59 questions and a noisy judge; one run per setting.
- Thinking is off.
- Captions come from the same model, so search quality depends on them.
