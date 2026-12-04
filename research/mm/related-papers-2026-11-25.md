# Related papers: reusing manga pages and regions in multimodal RAG

Date: 2026-11-25

Our setup in one line: Qwen3.8-27B (hybrid, linear-attention layers plus full attention) on vLLM, answering questions over Re:Verse manga pages with RAG plus multi-turn chat. Each page is about 1,150 image tokens. 55% of retrieved pages were already sent earlier, but prefix caching only reuses 15 to 20%, because pages show up in new orders and positions.

Every paper below was checked through a search result or its arXiv / venue page. Numbers are the authors' own claims. Papers with 2026 arXiv ids are mostly preprints (no venue yet), so read them with that in mind.

---

## (A) Page-level reuse: position-independent KV caching

The shared idea: cache each chunk (for us, each page) on its own, then glue cached chunks together at any position. The glue step loses the "cross-attention" between chunks, so most papers recompute a small set of tokens to fix it.

**1. CacheBlend: Fast Large Language Model Serving for RAG with Cached Knowledge Fusion**
EuroSys 2025. https://arxiv.org/abs/2405.16444
Reuses each chunk's KV cache wherever it appears and recomputes only a small set of tokens whose values changed the most. Built on vLLM, reports 2.2 to 3.3x faster time-to-first-token (TTFT).
Relation to us: this is the basic recipe ("reuse, then patch a few tokens") we would apply to each manga page.

**2. EPIC: Efficient Position-Independent Caching for Serving Large Language Models**
ICML 2025. https://arxiv.org/abs/2410.15332
Gives a name and a system to position-independent caching (PIC). Its LegoLink step fixes the extra "attention sink" each separately cached chunk creates at its start, recomputing only a few tokens.
Relation to us: cheap fix to try first; each cached page would otherwise act like a fake "start of prompt".

**3. MPIC: Position-Independent Multimodal Context Caching System for Efficient MLLM Serving**
arXiv 2502.01960 (2025). https://arxiv.org/abs/2502.01960
Brings PIC to images. Image KV caches are stored on disk and reused at any position, with most image tokens reused and a few recomputed. Built on vLLM, reports 54% lower TTFT than prefix caching.
Relation to us: closest existing system to our page-level goal, but it targets full-attention models, not hybrids.

**4. VLCache: Computing 2% Vision Tokens and Reusing 98% for Vision-Language Inference**
arXiv 2512.12977 (2025). https://arxiv.org/abs/2512.12977
Caches both the vision encoder output and the KV cache of each image, then recomputes a small, layer-dependent share of image tokens when the image comes back. Reports matching full recompute while computing only 2 to 5% of tokens. The author list includes Qwen team members.
Relation to us: skips both encoder and prefill for repeat pages, and comes from the Qwen side, so it is likely the most model-compatible reference. (Not the same paper as VL-Cache in section D.)

**5. CONDUIT: A Unified Residual-Stream Restoration Framework for KV Cache Reuse in Vision-Language Models**
EMNLP 2026 Findings. https://arxiv.org/abs/2609.05821
Training-free way to choose which cached image tokens to refresh when the same image appears after a different prefix, using the current question to rank them. Reports 97 to 99.5% of full quality with a 10% refresh budget.
Relation to us: tells us which tokens of a reused page to recompute for each new question.

**6. Visual Cache Reuse for Efficient Multimodal Inference (VisMemo)**
arXiv 2610.25136 (2026). https://arxiv.org/abs/2610.25136
A serving system that reuses KV entries for images that are similar but not identical, picking candidates by patch entropy, with a GPU/CPU/SSD cache.
Relation to us: bridges page-level and region-level reuse, since manga pages are often "almost the same" in parts.

**7. TurboRAG: Accelerating Retrieval-Augmented Generation with Precomputed KV Caches for Chunked Text**
EMNLP 2025. https://arxiv.org/abs/2410.07590
Precomputes each document's KV cache offline, then joins them with independent attention and reordered positions. Needs fine-tuning, reports about 8.6x lower TTFT on average.
Relation to us: shows the "fine-tune the model to accept glued chunks" path, which we probably want to avoid on a 27B model.

**8. Block-Attention for Efficient Prefilling**
ICLR 2025. https://arxiv.org/abs/2409.15355
Each retrieved passage becomes its own attention block, so its KV can be cached and reused. Without fine-tuning accuracy drops a lot; with fine-tuning it matches full attention.
Relation to us: a clear warning that naive gluing hurts accuracy, which matters for our "about 1% accuracy drop" budget.

**9. KVLink: Accelerating Large Language Models via Efficient KV Cache Reuse**
NeurIPS 2025. https://arxiv.org/abs/2502.16002
Precomputes each document's KV cache, fixes positions at inference, and adds small trainable "link tokens" between segments to restore cross-document attention.
Relation to us: link tokens between pages are a light option if training-free methods lose too much.

**10. APE: Faster and Longer Context-Augmented Generation via Adaptive Parallel Encoding**
ICLR 2025. https://arxiv.org/abs/2502.05431
Training-free. Encodes chunks in parallel and uses a shared prefix, a scaling factor, and a lower attention temperature so the result looks like normal sequential encoding. Keeps about 98% of RAG accuracy.
Relation to us: simple knobs we can test on top of cached pages without any training.

**11. From Prefix Cache to Fusion RAG Cache: Accelerating LLM Inference in Retrieval-Augmented Generation (FusionRAG)**
arXiv 2601.12904 (2026). https://arxiv.org/abs/2601.12904
Adds information about related chunks offline, then recomputes under 15% of tokens at query time. Reports much better F1 than older chunk-reuse baselines.
Relation to us: our page pool is small and fixed (308 pages), so "offline prep with related pages" is cheap for us.

**12. RAGCache: Efficient Knowledge Caching for Retrieval-Augmented Generation**
arXiv 2404.12457 (2024). https://arxiv.org/abs/2404.12457
Caches retrieved documents' KV in a tree with a prefix-aware eviction policy, and overlaps retrieval with inference.
Relation to us: a prefix-style baseline; it still needs the same order, which is exactly our problem.

**13. SGLang: Efficient Execution of Structured Language Model Programs (RadixAttention)**
NeurIPS 2024. https://arxiv.org/abs/2312.07104
RadixAttention keeps KV caches in a radix tree so any shared prefix across calls is reused automatically.
Relation to us: the standard prefix-cache baseline next to vLLM's, to report against.

**14. CacheGen: KV Cache Compression and Streaming for Fast Large Language Model Serving**
SIGCOMM 2024. https://arxiv.org/abs/2310.07240
Compresses saved KV caches into small bitstreams so they can be loaded from storage or network quickly.
Relation to us: each page's KV is large, so storing many cached pages off-GPU will need something like this.

**15. QV-PIC: Query-Aware Visual Position-Independent Caching for Efficient RAG Serving**
arXiv 2608.12121 (2026). https://arxiv.org/abs/2608.12121
Renders text chunks as images, caches their KV offline, and at query time keeps low resolution everywhere plus high resolution only where the question needs it.
Relation to us: the "coarse everywhere, sharp where it matters" idea could apply to manga pages too.

---

## (B) KV reuse for hybrid / SSM models

The shared problem: a linear-attention or Mamba layer keeps one running "state" that mixes the whole history. You cannot cut it at an arbitrary token or move it to a new position the way you can with per-token KV entries.

**16. Marconi: Prefix Caching for the Era of Hybrid LLMs**
MLSys 2025. https://arxiv.org/abs/2411.19379
Prefix caching for hybrids that stores both KV entries and SSM states, and decides what to keep by how much memory and compute each entry saves. Reports 4.5 to 34x higher hit rates than vLLM/SGLang extended to hybrids.
Relation to us: explains why our hybrid model gets even less prefix reuse; it is still prefix-only, not position-independent.

**17. HYPIC: Position-Independent Caching for Hybrid-Attention LLM Serving**
arXiv 2607.01299 (2026). https://arxiv.org/abs/2607.01299
Caches a per-segment "transition" for the linear-attention layers, repairs cross-segment attention with a small recomputed window, and runs cache-miss prefill in parallel. Reports 3.25x lower TTFT than prefix caching. One author also worked on EPIC.
Relation to us: the most direct text-only answer to "page-level PIC on a hybrid model".

**18. Bridging the Gap: Position-Independent Cache Reuse for Hybrid SSM-Attention Architectures (also called HyPIC)**
NeurIPS 2026 poster. https://neurips.cc/virtual/2026/poster/152513 (code: https://github.com/Lenovo-ICI/HyPIC)
Adapts offline SSM chunk caches to new contexts with residual state propagation, decay correction, and recompute of a few boundary tokens. Reports 2x TTFT speedup. A different group from item 17, despite the same short name.
Relation to us: second, peer-reviewed take on the same problem; compare the two before building our own.

**19. LinearKV: One Cached State Suffices for Position-Independent Caching in Hybrid LLMs**
arXiv 2608.11231 (2026). https://arxiv.org/abs/2608.11231
Training-free. Instead of exactly combining all cached linear states, it starts each linear layer from just one cached state. Reports TTFT at 0.46x of full prefill.
Relation to us: very simple trick worth testing first on Qwen3.8's linear layers.

**20. Just Let Linear States Forget the Distant Past: Prefix Caching via Suffix Replay for Hybrid LLMs (SuffixReplay)**
arXiv 2609.33477 (2026). https://arxiv.org/abs/2609.33477
Rebuilds the linear state at any cut point by replaying only a recent window of inputs, since linear attention decays old inputs. Built into SGLang.
Relation to us: could raise the prefix reuse we already get from 15 to 20% without full PIC.

**21. SinkState: On-the-Fly SVD of Recurrent States for Efficient Hybrid LLM Serving**
arXiv 2611.14246 (2026). https://arxiv.org/abs/2611.14246
Finds that hybrid recurrent states are low-rank and stores them compressed, cutting state memory up to 2.6x.
Relation to us: side reading; useful if we cache one linear state per page and memory becomes the limit.

---

## (C) Region-level: visual token pruning, merging, dedup

The shared idea: many image tokens repeat or do not matter, so drop or merge them. Most work looks inside one image; only a few look across images.

**22. Token Merging: Your ViT But Faster (ToMe)**
ICLR 2023 (oral). https://arxiv.org/abs/2210.09461
Merges similar tokens inside a vision transformer instead of dropping them. About 2x throughput with a tiny accuracy loss.
Relation to us: the classic "merge look-alike tokens" method that cross-page dedup would extend.

**23. FastV: An Image is Worth 1/2 Tokens After Layer 2**
ECCV 2024. https://arxiv.org/abs/2403.06764
Notices that after layer 2 the model barely looks at most image tokens, so it drops half of them. About 45% fewer FLOPs.
Relation to us: easy baseline, but it uses attention scores, which do not fit cleanly with cached pages or linear layers.

**24. SparseVLM: Visual Token Sparsification for Efficient Vision-Language Model Inference**
ICML 2025. https://arxiv.org/abs/2410.04417
Uses the text question to pick which image tokens to keep, and recycles pruned tokens into a few compact ones. Training-free.
Relation to us: question-dependent pruning conflicts with caching (the kept set changes per question), a trade-off we must handle.

**25. VisionZip: Longer is Better but Not Necessary in Vision Language Models**
CVPR 2025. https://arxiv.org/abs/2412.04467
Keeps a few dominant tokens and merges the rest by similarity before they reach the LLM. About 8x faster prefill at 95% performance.
Relation to us: question-independent, so a zipped page can still be cached and reused.

**26. PyramidDrop: Accelerating Your Large Vision-Language Models via Pyramid Visual Redundancy Reduction**
CVPR 2025. https://arxiv.org/abs/2410.17247
Drops more image tokens in deeper layers, since redundancy grows with depth.
Relation to us: suggests keeping early layers full and pruning later, which pairs with partial-recompute caching.

**27. LLaVA-PruMerge: Adaptive Token Reduction for Efficient Large Multimodal Models**
arXiv 2403.15388 (2024). https://arxiv.org/abs/2403.15388
Keeps important tokens using vision-encoder attention, then merges the rest into them by key similarity. Around 32 tokens per image on LLaVA-1.5.
Relation to us: another question-independent baseline for shrinking each page.

**28. TrimTokenator-LC: Towards Adaptive Visual Token Pruning for Large Multimodal Models with Long Contexts**
arXiv 2512.22748 (2025). https://arxiv.org/abs/2512.22748
Splits redundancy into "inside one image" and "across images", sets a token budget per image, then filters across images for diversity. Removes up to 80% of tokens.
Relation to us: closest to cross-page dedup, but it prunes per request and does not connect to caching.

**29. AVAM: Universal Training-free Adaptive Visual Anchoring Embedded into Multimodal Large Language Model for Multi-image Question Answering**
arXiv 2508.17860 (2025). https://arxiv.org/abs/2508.17860
Keeps connected key regions across several images instead of scattered tokens, plus a decoding step that mixes full and compressed views.
Relation to us: region-shaped (not token-shaped) selection fits manga panels and characters.

**30. Don't Look Twice: Faster Video Transformers with Run-Length Tokenization (RLT)**
NeurIPS 2024. https://arxiv.org/abs/2411.05222
Removes patches that do not change over time (by pixel difference) and keeps one copy plus a "how long" embedding.
Relation to us: the cleanest "exact near-duplicate patch dedup" idea; manga backgrounds repeat like static video.

**31. DyCoke: Dynamic Compression of Tokens for Fast Video Large Language Models**
CVPR 2025 (per the code repo). https://arxiv.org/abs/2411.15024
Merges tokens that repeat across nearby video frames, then prunes the KV cache step by step during decoding.
Relation to us: cross-frame merging is the video version of our cross-page region dedup.

---

## (D) Multimodal KV compression (VL-Cache family)

**32. VL-Cache: Sparsity and Modality-Aware KV Cache Compression for Vision-Language Model Inference Acceleration**
ICLR 2025. https://arxiv.org/abs/2410.23317
Gives each layer its own cache budget based on attention sparsity, and scores image tokens using text-to-image attention. Near full quality with 10% of the KV cache.
Relation to us: already known; a compressed page cache would make storing many reusable pages cheaper.

**33. LOOK-M: Look-Once Optimization in KV Cache for Efficient Multimodal Long-Context Inference**
EMNLP 2024 Findings. https://arxiv.org/abs/2406.18139
Prunes image KV once during prefill (favoring text), then merges pruned image KV into kept entries. Up to 80% less KV memory on multi-image tasks.
Relation to us: tested on MileBench multi-image tasks, which look like our many-pages prompts.

---

## (E) Manga / comic and multi-page benchmarks

**34. Re:Verse: Can Your VLM Read a Manga?**
ICCV 2025 Workshop (AISTORY). https://arxiv.org/abs/2508.08508
Our dataset. 308 annotated items from 11 chapters of Re:Zero Arc 1, with tasks on story generation, dialogue grounding, and order over time. Models do well on single panels but fail at continuity across pages.
Relation to us: our benchmark; its finding that encoders miss cross-page continuity matters for any compression we do.

**35. MangaVQA and MangaLMM: A Benchmark and Specialized Model for Multimodal Manga Understanding**
EACL 2026 Findings. https://arxiv.org/abs/2505.20298
526 hand-written QA pairs on two-page manga spreads, plus an OCR benchmark, and a Qwen2.5-VL model fine-tuned for manga.
Relation to us: a second manga QA set to check that our reuse tricks do not hurt accuracy only on Re:Verse.

**36. MangaUB: A Manga Understanding Benchmark for Large Multimodal Models**
arXiv 2407.19034 (2024). https://arxiv.org/abs/2407.19034
Single-panel and multi-panel questions on manga. Models recognize content well but struggle with meaning across panels.
Relation to us: smaller, panel-level checks for region-level dedup.

**37. CoMix: A Comprehensive Benchmark for Multi-Task Comic Understanding**
NeurIPS 2024 Datasets and Benchmarks. https://arxiv.org/abs/2407.03550
About 3.8k comic pages with detection, speaker ID, and character re-identification labels across manga and Western comics.
Relation to us: character re-ID labels could tell us where "the same character" repeats, ground truth for region dedup.

**38. ComicsPAP: understanding comic strips by picking the correct panel**
ICDAR 2025. https://arxiv.org/abs/2503.08561
Over 100k "pick the missing panel" questions in five subtasks; big models score near chance.
Relation to us: multi-image comic test that stresses cross-panel reasoning, where dedup could hurt.

**39. MileBench: Benchmarking MLLMs in Long Context**
COLM 2024. https://arxiv.org/abs/2404.18532
6,440 samples averaging about 15 images each, including needle-in-a-haystack and image retrieval.
Relation to us: standard many-image long-context test used by KV compression papers like LOOK-M.

**40. MMLongBench-Doc: Benchmarking Long-context Document Understanding with Visualizations**
NeurIPS 2024 Datasets and Benchmarks. https://arxiv.org/abs/2407.01523
About 1,080 questions over documents averaging about 47 pages; GPT-4o gets around 43 to 45 F1.
Relation to us: a long multi-page benchmark outside manga to show our method generalizes.

**41. M3DocRAG: Multi-modal Retrieval is What You Need for Multi-page Multi-document Understanding**
arXiv 2411.04952 (2024), later ICCV 2025 Workshop as M3DocVQA. https://arxiv.org/abs/2411.04952
Page-image RAG: ColPali retrieves top-k page images, then Qwen2-VL answers. Adds the M3DocVQA benchmark (40k+ pages).
Relation to us: the same "retrieve page images, feed to a VLM" pipeline as ours, so it is a natural second workload.

**42. Hierarchical multimodal transformers for Multi-Page DocVQA (MP-DocVQA)**
arXiv 2212.05935 (2022). https://arxiv.org/abs/2212.05935
Introduces MP-DocVQA (documents of 1 to 20 pages) and a model that summarizes each page then answers.
Relation to us: older but widely used multi-page QA baseline.

---

## Top 5 to read first

1. **MPIC** (2502.01960). Closest system to our page-level goal: image KV reused at any position, on vLLM.
2. **VLCache** (2512.12977). Reuses both encoder output and KV for repeat images with about 2% recompute, from Qwen-affiliated authors.
3. **HYPIC** (2607.01299). Position-independent caching for hybrid-attention models, which is exactly our model type (read with LinearKV, 2608.11231, and the NeurIPS 2026 HyPIC poster).
4. **CacheBlend** (2405.16444). The base "reuse, then recompute a few tokens" method that most later work builds on.
5. **VisMemo / Visual Cache Reuse** (2610.25136). Approximate reuse for similar (not identical) images, the first step toward region-level reuse.

## Gaps we could fill

No paper we found puts all three pieces together: images, position-independent reuse, and a hybrid model. Multimodal PIC papers (MPIC, VLCache, CONDUIT) assume full attention. Hybrid PIC papers (HYPIC, LinearKV, the NeurIPS HyPIC) are text-only. So page-level reuse for multi-image RAG on a hybrid model like Qwen3.8 looks open. On the region side, token pruning work (TrimTokenator-LC, AVAM) removes cross-image repeats only inside a single request and throws the result away. Video work (RLT, DyCoke) dedups only between neighbor frames. Nobody seems to keep a shared, cached "dictionary" of repeated regions (the same character, the same background) that is reused across pages, questions, and turns. Comic benchmarks with character re-ID labels (CoMix) could give ground truth for how much such dedup is possible.
