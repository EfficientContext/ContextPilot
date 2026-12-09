# Model search: let the model pick the page groups

**Date:** 2026-12-09
**Scripts:** `model_search.py` (search), `stress_groups.py --pick ms1|ms2`
(answers). Results on the box: `/root/mm/data/model_search.jsonl`,
`model_search_timed.jsonl`, `offload_ms1_c1.jsonl`, `offload_ms2_c1.jsonl`.
**Why:** word search (BM25) misses evidence because the captions lack the
question's words, and scoring whole groups did not help
(group-search-2026-12-09.md). The model understands meaning, so let it choose.

## How it works

One text-only call per question: every page caption of the chapter (in reading
order, about 4,200 tokens), then the question, then "which pages show the
information needed? up to 4 page numbers, most important first". The pages
named map to their fixed groups of 6, in order of first mention; groups never
named follow in word-search order. The caption list comes first, so questions
about the same chapter share it as a cached prefix (68% of the search call's
tokens came from the cache). Asking for group numbers instead failed: the
model replied with page numbers.

## Recall (questions with all evidence fetched, of 59)

| Search | 1 group (6 pages) | 2 groups (12) | 3 groups (17) |
|---|---|---|---|
| Words (BM25), best variant | 29 | 45 | 52 |
| **Model** | **40** | **54** | **58** |
| Best possible | 43 | 59 | 59 |

Two runs of the search gave the same top 2 groups for 57 of 59 questions.

## Answers and cache (mixed-chapter stream, one at a time, 28 GB CPU cache)

| Setup | Pages | From cache | Wait for first word | + search call | Right (of 59) |
|---|---|---|---|---|---|
| Top 4 + neighbours (words) | 10 | 2% | 2.57 s | none | 33 |
| Top 2 hits, groups of 6 (words) | 9.9 | 34% | 1.91 s | none | 29 |
| **Model search, 1 group** | **6** | **41%** | **0.96 s** | **0.46 s** | **33** |
| **Model search, 2 groups** | **11.6** | 32% | 2.11 s | 0.46 s | **39** |

When all evidence was fetched, model search with 2 groups got 38 of 54 right
(the evidence-only ceiling is 51 of 59).

## What this says

1. **The model finds the right pages far better than word search:** 40 vs 29
   questions with one group, 54 vs 45 with two, close to the best possible.
2. **One group is the efficient choice:** same accuracy as before (33) with
   6 pages instead of 10, and answers start in about 1.4 s including the
   search call, against 1.9 to 2.6 s.
3. **Two groups is the accurate choice:** 39 right, the best of any search
   setup so far (previous best 34 to 35), at the same total wait as
   neighbours (about 2.6 s).
4. **It keeps the cache reuse:** fixed groups still repeat (32 to 41% from
   cache), and the search call itself is mostly cached.

## Caveats

- The questions, captions, answers and judge all come from the same model,
  which may favour model search. A different question writer would be a
  fairer test.
- One run per answer setting, 59 questions, noise about 3 to 4 questions.
- The search call times were measured one at a time on a quiet server.
- Thinking off everywhere.
