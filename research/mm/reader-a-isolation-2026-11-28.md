# Reader A test: what does reading each page on its own cost?

**Date:** 2026-11-28
**Script:** `isolate_pages.py` (results on the box: `/root/mm/data/isolate_pages.jsonl`)
**Background:** EXPLAINER.md 3.4 to 3.7 (the two readers, idea 3: look pages up by name)

## What we tested

A page store for Reader A (the 16 normal attention layers) needs each page's
notes to be written without looking at other pages. We ran Qwen3.8 in
Hugging Face transformers with our own mask on those 16 layers:

- **normal:** every token sees all earlier tokens (what vLLM does)
- **isolated:** a page's tokens see only the prompt start and their own page;
  the question text after the pages still sees everything

Reader B (the 48 running-summary layers) and the vision encoder are left
unchanged. No repair step. Accuracy only, no speed: nothing is cached here.
Same 59 multi-page questions, same answer prompt and 0/1/2 judge as before.

## Results

| Pages shown | Normal | Reader A isolated |
|---|---|---|
| Only the evidence pages | 50 of 59 (85%) | **28 of 59 (47%)** |
| RAG's 4 pages, reading order | 21 of 59 (36%) | 15 of 59 (25%) |
| ...of which RAG found all evidence (20) | 18 | 11 |
| ...of which RAG missed some evidence (39) | 3 | 4 |

With only the evidence pages, 24 questions were right only in normal mode, 2
only in isolated mode. Of the 24 lost, 8 became "cannot tell" and the rest
became wrong answers (for example, a wrong order of events).

## What this says

1. **Fully isolated pages lose a lot.** About 4 in 10 answers that were right
   become wrong. These questions were chosen because they need two pages
   joined, so this is close to a worst case, but it is the case we care about.
2. **The question seeing all pages at the end is not enough.** The model does
   much of its joining *while reading the pages*, not only at the question.
3. **This matches the papers.** CacheBlend reports a large drop with no
   repair, and recovers most of it by re-reading about 15% of each page's
   tokens with the other pages in view. Our result says the repair step is
   not optional.

## Caveats

- Normal mode gets 85%, not about 100%: the questions were picked from one
  vLLM run, and this run differs a little in numbers (transformers, 16-bit
  activations; vLLM uses FP8 activations). Both modes share this setup, so the
  comparison is fair.
- Reader B still mixes all pages here. In a real page store it would be
  isolated too, which could hurt more.
- 59 questions is small: the evidence-pages drop (50 to 28) is far outside
  chance; the RAG drop (21 to 15) is less certain.

## Next

Repair test: let a small share of each page's tokens (for example 10 to 20%)
see the other pages, and measure how much accuracy comes back. Questions to
settle: which tokens to repair (CacheBlend picks the ones whose notes change
most; simpler picks are the speech-bubble tokens or a random share), and how
many.

## Repair test (2026-11-29)

**Script:** `repair_pages.py` (results on the box: `/root/mm/data/repair_pages.jsonl`)

This copies a real page store with a repair step, the way CacheBlend does it:
each page is first read on its own and its Reader A notes (K and V) are kept.
Then a share of each page's tokens is re-read with all pages in view, and only
those tokens get fresh notes. Every other page token keeps its "on its own"
notes. Evidence pages only, 59 questions.

| Setting | Right (of 59) |
|---|---|
| Normal (all pages see each other) | 50 |
| No repair | 32 |
| Repair 15%, tokens that change most | 38 |
| Repair 15%, random tokens | 36 |
| Repair 30%, tokens that change most | **41** |
| Repair 50%, tokens that change most (run 2026-11-29) | **45** |

("Change most" = largest difference in notes at the first Reader A layer,
with and without the other pages in view, as CacheBlend picks them.)

**What this says:**

1. **Repair helps, but not enough yet.** 15% repaired wins back about a third
   of the loss (32 to 38); 30% wins back half (32 to 41). At 30% we would
   still be 9 questions short of normal, and 30% re-read is a big share of the
   saving gone.
2. **The clever pick barely beats random** (38 vs 36, within chance on 59
   questions). So which tokens matters less than how many.
3. **Manga multi-page questions need more repair than CacheBlend reports for
   text.** Our questions were picked because they need two pages joined, so
   this is a hard case, and Reader B is not isolated here at all (a real store
   would isolate it too).

Note: the no-repair setting here (32) differs a little from the first test
(28) because only the notes are swapped, while the hidden states that feed
Reader B still see all pages. Both say the same thing.

**50% repair (added 2026-11-29): 45 of 59**, 5 short of normal. The curve:
0% 32, 15% 38, 30% 41, 50% 45, 100% 50. Each extra share of re-reading buys
back a few questions; there is no point where a small repair is enough. With
half of every page re-read, the Reader A saving is at most half.
