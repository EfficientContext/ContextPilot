# Multimodal (manga): first look

**Date:** 2026-11-23
**Covers:** getting the suggested manga datasets, and checking that our model
reads manga pages on the GPU box.

## The short version

1. **The model reads manga.** Qwen3.8-27B-FP8 has a vision part, and vLLM
   accepts images with our usual settings (no change needed). On 85 two-page
   multiple-choice questions from ChrOMIC it gets **70.6%** right (chance is
   25%), thinking off.
2. **A page costs about 700 to 1,600 tokens**, depending on its size. A whole
   18-page chapter fits in one prompt (12,803 tokens) and is answered in about
   3 seconds. Our 65k context fits roughly 40 to 90 pages.
3. **ChrOMIC itself has almost no repeated pages.** Its 300 manga questions use
   600 page images, of which 590 are different (2% repeats). Each question looks
   at its own two pages. So repetition will not come "for free" from the
   dataset. It comes from how the questions are asked:
   - several questions about the same chapter in **one conversation** (the
     chapter's pages are sent again every turn), or
   - **RAG**, where different questions fetch the same pages, or
   - **one long prompt** holding a whole chapter, asked many questions.
4. **Re:Verse is the better fit** (questions about story across many pages),
   but it is gated on Hugging Face. It needs a Hugging Face login that has
   accepted its terms (see "Still to do").

## The datasets

| Dataset | Where | What it is | Multi-page? | Status |
|---|---|---|---|---|
| Re:Verse | HF `sochastic/Re-Verse` (the message said "stochastic/Re-Versel") | 308 pages, 11 chapters of one manga; story, next-page and character tasks | Yes | Gated. Needs login + terms. 642 files. |
| ChrOMIC | GitHub `daydayup586/ChrOMIC` (no HF copy found) | 998 multiple-choice questions on comic pages: 553 GoComics strips, 300 manga questions (2 pages each, 89 chapters, from MangaDex), 145 without image links | 2 pages per question | Manga part downloaded (590 pages, 657 MB) |
| MangaVQA / MangaLMM | GitHub `manga109/MangaLMM`, built on Manga109 | 526 hand-written questions | Mostly single page | Needs a Manga109 license request |

ChrOMIC detail: 32 chapters have 4 or more questions (200 questions in total).
These are the natural units for a "many questions about one chapter" test.

## What we measured

`probe_model.py` on the box (thinking off, temperature 0):

| Check | Result |
|---|---|
| Tokens for one page (5 pages, 1082 px wide) | 1,634 each |
| 2-page multiple choice, 85 questions from the 10 biggest chapters | 60 correct (70.6%) |
| One prompt with a whole chapter | 18 pages, 12,803 tokens, 2.9 s, correct answer |
| Repeated page images, all 300 questions | 2% |
| vLLM prefix cache hit rate during the probe | 1.8% |

## What this means for the plan

- The reuse opportunity is in the **setup**, not the raw dataset. The next
  experiment should build that setup on purpose and measure it:
  1. **One conversation per chapter:** ask all of a chapter's questions in a
     row with the pages kept in context. Measure how many image tokens are
     re-sent, and how much vLLM's prefix cache already saves.
  2. **RAG per question:** fetch the top-k pages of the chapter for each
     question. Measure how often the same pages come back, and whether
     reordering them (ContextPilot's existing `multimodal` module does this for
     video frames) makes more of the prompt shareable.
- Beyond whole repeated pages, the paper idea is **parts** of pages that repeat
  (same character, same background) and parts that do not matter for the
  question. VL-Cache's finding (question words point at the image parts that
  matter; keeping ~10% of image memory keeps accuracy) is the reference here.

## Still to do

- **Re:Verse access:** accept the terms at
  huggingface.co/datasets/sochastic/Re-Verse with your own account, then log in
  on the box (`hf auth login`) so it can download.
- Read VL-Cache and related papers properly.

## Files

- `research/mm/fetch_chromic.py`: downloads ChrOMIC manga pages (box:
  `/root/mm/data/chromic_pages/`, item list `/root/mm/data/chromic_manga_items.json`).
- `research/mm/probe_model.py`: the checks above.

## Re:Verse (downloaded 2026-11-23)

**Terms:** non-commercial research only, never redistribute, credit Yen Press
in any publication. The data stays on the box (`/root/mm/data/reverse/`). Do
not copy it into the repo or push it anywhere.

**What is in it:** 308 page images (11 chapters, 18 to 41 pages each, about
900 x 1300 px), the light novel text for each chapter, and a box file per page
marking 12 characters plus three kinds of text box (dialogue, speech, text).
**There are no ready-made questions.** The paper's tasks (story summary,
next-page prediction, matching dialogue to characters) are built from these, so
we write our own questions.

**What repeats** (`reverse_stats.py`, from the boxes):

| Measure | Result |
|---|---|
| Subaru appears on | 271 of 308 pages (88%) |
| Emilia / Felt / Elsa appear on | 123 / 96 / 94 pages |
| Next page shares characters with the previous one | 68% on average |
| Page area covered by character boxes | about 51% |
| Page area covered by text boxes | about 15% |
| Page area that is neither (background) | at most about 34% |

**What it costs the model** (`reverse_probe.py`, thinking off):

| Check | Result |
|---|---|
| Tokens per page | 1,150 |
| Chapter 3, one prompt | 18 pages, 21,877 tokens, 7.0 s, good summary |
| Chapter 5, one prompt | 41 pages, 54,451 tokens, 18.6 s, good summary |
| Chapter 5 sent again, same order | **0.6 s** (vLLM reused the stored image memory) |

**What this means:**

- **Whole repeated pages, in the same order at the start of the prompt, are
  already cheap.** vLLM's prefix cache makes the second read 30 times faster.
  So "send the same chapter again" is not where the research is.
- **The open problem is everything that breaks that.** With RAG, each question
  fetches a *different subset* of pages in a different order, so the prompt no
  longer starts the same way and the stored memory is not reused, even though
  most pages were seen before. That is the reuse gap to measure next.
- **Inside pages, the same characters repeat constantly** (Subaru on 88% of
  pages, 68% overlap between neighbouring pages). This is the near-duplicate
  version of the problem at the level of image regions, and the most novel
  angle for a paper.

**Next experiment:** RAG over Re:Verse chapters. For a set of questions per
chapter, fetch the top-k pages each time and measure (1) how many of the
fetched pages were already seen earlier, and (2) how much vLLM's prefix cache
actually reuses, with and without reordering the pages so earlier-seen pages
come first. We need a question set first: either write questions from the
light-novel text, or use the paper's tasks (next-page prediction needs no
extra labels).

## RAG reuse: first measurement (2026-11-23)

**What we built** (all in `research/mm/`, run on the box):

- `caption_pages.py`: Qwen writes a 3 to 5 sentence searchable description of
  every Re:Verse page (308 pages, all done). Captions stay on the box
  (`/root/mm/data/reverse_captions.jsonl`), since they describe licensed pages.
- `page_retriever.py`: BM25 keyword search over those captions (plus the
  dataset's character names). Pure Python, no downloads.
- `rag_reuse.py`: runs "sessions" (several questions about one chapter, asked
  in a row), fetches the top-k pages per question, and counts how much image
  work repeats, under three page orders: best match first (`score`), reading
  order (`chrono`), and pages seen earlier first (`seen_first`). `--mode real`
  sends the prompts to vLLM and reads how many tokens it actually reused.
- The Makefile now starts vLLM with `--enable-prompt-tokens-details`, so
  responses report cached tokens.

**Questions used are placeholders**: per chapter, "What does <character> do?"
for its 4 most frequent characters, plus how the chapter begins and ends and
who fights whom (11 sessions, 77 questions). Good enough to measure reuse;
the real question set waits on the PhD's choice.

**Results** (k = 4 pages per question, 308 pages sent per order):

| Page order | Pages seen earlier in the session | Reusable as a matching start (simulated) | Actually reused by vLLM | Total prefill time |
|---|---|---|---|---|
| Best match first | 55% | 23% | 15% | 62.5 s |
| Reading order | 55% | 35% | 18% | 54.9 s |
| Seen pages first | 55% | 37% | 20% | 53.8 s |

With k = 8 the "seen earlier" share is 62%, but the plain RAG order reuses even
less (18% simulated). Searching the whole book instead of one chapter: 31% seen
earlier.

**What this says:**

1. **Over half the image work in a RAG session is repeated** (55% of fetched
   pages were already sent for an earlier question).
2. **Plain RAG wastes most of it.** Reordering pages helps a bit (15% to 20%
   actually reused, 14% less prefill time), but most repeated pages are still
   processed again.
3. **The model's design caps prefix reuse.** Qwen3.8 is a hybrid model (part of
   it keeps a running summary instead of per-token memory). vLLM sets its cache
   block to 832 tokens for it and, in practice, only reuses a prompt start that
   ends where an earlier prompt's saved state is: when all 4 pages matched an
   earlier prompt, vLLM reused them (36 of 36 cases); when only the first 1 to 3
   pages matched, it usually reused nothing (71 of 87 cases).
4. So the gap between 20% (reused) and 55% (repeated) is the opportunity.
   Two ways to close it:
   - **Make prompts share an identical start on purpose.** ContextPilot's
     `multimodal/canonical.py` already does this for video ("pin a core set of
     frames to the front of every prompt", written for hybrid models). Next:
     try it on manga, for example pinning each chapter's most-fetched pages.
   - **Reuse pages wherever they sit in the prompt** (position-independent
     reuse). Harder, and closer to the papers the PhD pointed at.

**Retrieval quality caveat:** keyword search over captions is rough (for one
test question it returned a page about a different event). That does not change the
reuse numbers much, but answer accuracy will need better search (an embedding
model, which means one more download).
