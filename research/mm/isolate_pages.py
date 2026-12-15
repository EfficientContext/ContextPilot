"""Reader A test: does reading each page on its own hurt the answers?

Qwen3.8 mixes two kinds of layers (EXPLAINER.md 3.4):
  full_attention   16 layers, "Reader A": each token looks back at earlier tokens
  linear_attention 48 layers, "Reader B": one running summary
A page store that reuses a page's Reader A notes in any position needs those
notes to be written without looking at other pages. This script measures what
that costs in accuracy. It runs the model in Hugging Face transformers, which
lets us give the Reader A layers our own mask:

  normal    every token sees all earlier tokens (what vLLM does)
  isolated  tokens of a page see only the prompt start and their own page;
            the question text after the pages sees everything

Reader B layers are left unchanged in both modes. Positions are the normal
ones, which is what a page store gives after renumbering (exact for RoPE).
The vision encoder already reads each image on its own, so it is unchanged.
Accuracy only: nothing is cached or reused, so there are no speed numbers.

Question sets (the 59 kept multi-page questions):
  evidence  only the question's evidence pages
  rag       the 4 pages RAG fetched, in reading order (rag_real_q_k4.jsonl)

Answers use the same prompt as check_questions.py (greedy, 120 tokens). The
judge is the same model in normal mode with the same 0/1/2 rubric.

    /root/vllm/bin/python isolate_pages.py --check      # mask path sanity check
    /root/vllm/bin/python isolate_pages.py              # full run, resumable
"""
import argparse, json, os, sys, time

os.environ.setdefault("HF_HOME", "/workspace/.hf_home")
os.environ.setdefault("HF_HUB_OFFLINE", "1")
os.environ.setdefault("TRANSFORMERS_DISABLE_DEEPGEMM_LINEAR", "1")

import torch
import torch.nn.functional as F
from PIL import Image
from transformers import AutoConfig, AutoProcessor, Qwen3_5ForConditionalGeneration
from transformers.integrations import finegrained_fp8


def _fp8_linear_torch(input, weight, weight_scale_inv, block_size=None, bias=None, activation_scale=None):
    """Plain PyTorch stand-in for the FP8 kernel transformers would download
    from the Hub: undo the per-block weight scaling, then a normal matmul.
    Slower, and activations stay 16-bit (vLLM quantizes them to FP8), so
    numbers differ slightly from vLLM. Both modes below use it, so the
    normal-vs-isolated comparison is fair."""
    if block_size is None:
        w = weight.to(input.dtype) * weight_scale_inv.to(input.dtype)
    else:
        bo, bi = block_size
        s = weight_scale_inv.float().repeat_interleave(bo, 0)[:weight.shape[0]]
        s = s.repeat_interleave(bi, 1)[:, :weight.shape[1]]
        w = (weight.float() * s).to(input.dtype)
    return F.linear(input, w, bias)


finegrained_fp8.finegrained_fp8_linear = _fp8_linear_torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_questions import answer_text, judge_text, score_of  # noqa: E402

MODEL = "Qwen/Qwen3.8-27B-FP8"
DATA = "/root/mm/data"
SHARED, TAIL = 0, -1


class Runner:
    def __init__(self):
        self.proc = AutoProcessor.from_pretrained(MODEL)
        # The checkpoint's skip list has leftovers from the MoE design ("mlp.gate",
        # "mlp.shared_expert_gate"). transformers matches by substring, so "mlp.gate"
        # also skips "mlp.gate_proj", which then loads FP8 bytes without their scale
        # and the model outputs gibberish. Drop the leftovers.
        config = AutoConfig.from_pretrained(MODEL)
        qc = config.quantization_config
        qc["modules_to_not_convert"] = [m for m in qc["modules_to_not_convert"]
                                        if not m.endswith(("mlp.gate", "mlp.shared_expert_gate"))]
        self.model = Qwen3_5ForConditionalGeneration.from_pretrained(
            MODEL, config=config, dtype="auto", device_map="cuda", attn_implementation="sdpa").eval()
        tok = self.proc.tokenizer
        self.vs = tok.convert_tokens_to_ids("<|vision_start|>")
        self.ve = tok.convert_tokens_to_ids("<|vision_end|>")
        eos = self.model.generation_config.eos_token_id
        self.eos = set(eos if isinstance(eos, list) else [eos])

    def inputs(self, images, text):
        content = [{"type": "image"} for _ in images] + [{"type": "text", "text": text}]
        prompt = self.proc.apply_chat_template([{"role": "user", "content": content}], tokenize=False,
                                               add_generation_prompt=True, enable_thinking=False)
        imgs = [Image.open(p).convert("RGB") for p in images] or None
        return self.proc(text=[prompt], images=imgs, return_tensors="pt").to("cuda")

    def segments(self, ids):
        """Per token: SHARED (prompt start), page number 1..n, or TAIL (after the last page)."""
        seg = torch.full_like(ids, SHARED)
        starts = (ids == self.vs).nonzero().flatten().tolist()
        ends = (ids == self.ve).nonzero().flatten().tolist()
        if not starts:
            return seg
        prev = starts[0]
        for i, (s, e) in enumerate(zip(starts, ends), 1):
            seg[prev:e + 1] = i  # text between pages goes with the next page
            prev = e + 1
        seg[prev:] = TAIL
        return seg

    def mask(self, ids, isolated):
        n = len(ids)
        causal = torch.ones(n, n, dtype=torch.bool, device=ids.device).tril()
        if not isolated:
            return causal[None, None]
        seg = self.segments(ids)
        q, k = seg[:, None], seg[None, :]
        ok = (k == SHARED) | (q == k) | (q == TAIL)
        return (causal & ok)[None, None]

    def positions(self, inp):
        ids = inp["input_ids"]
        if "image_grid_thw" not in inp:
            return torch.arange(ids.shape[1], device=ids.device).view(1, 1, -1).expand(3, 1, -1), 0
        pos, delta = self.model.model.get_rope_index(
            ids, image_grid_thw=inp["image_grid_thw"], attention_mask=torch.ones_like(ids),
            mm_token_type_ids=inp["mm_token_type_ids"])
        return pos, int(delta.flatten()[0])

    @torch.no_grad()
    def prefill(self, inp, isolated):
        pos, delta = self.positions(inp)
        extra = {k: inp[k] for k in ("pixel_values", "image_grid_thw", "mm_token_type_ids") if k in inp}
        out = self.model(input_ids=inp["input_ids"], position_ids=pos, use_cache=True,
                         attention_mask={"full_attention": self.mask(inp["input_ids"][0], isolated),
                                         "linear_attention": None}, **extra)
        return out, delta

    @torch.no_grad()
    def generate(self, images, text, isolated=False, max_new=120):
        inp = self.inputs(images, text)
        n = inp["input_ids"].shape[1]
        out, delta = self.prefill(inp, isolated)
        cache, toks = out.past_key_values, []
        nxt = out.logits[0, -1].argmax()
        for step in range(max_new):
            if int(nxt) in self.eos:
                break
            toks.append(int(nxt))
            p = torch.full((3, 1, 1), n + step + delta, device="cuda")
            out = self.model(input_ids=nxt.view(1, 1), position_ids=p, past_key_values=cache, use_cache=True)
            cache, nxt = out.past_key_values, out.logits[0, -1].argmax()
        return self.proc.tokenizer.decode(toks, skip_special_tokens=True).strip(), n

    def judge(self, q, resp):
        return score_of(self.generate([], judge_text(q, resp), max_new=3)[0])


def load_sets():
    files = {json.loads(l)["page"]: json.loads(l)["file"] for l in open(f"{DATA}/reverse_captions.jsonl")}
    qs = [json.loads(l) for l in open(f"{DATA}/reverse_questions_checked.jsonl")]
    qs = {q["qid"]: q for q in qs if q["multi_page"]}
    rag = {r["qid"]: r["pages"] for r in map(json.loads, open(f"{DATA}/rag_real_q_k4.jsonl"))
           if r["order"] == "chrono"}
    sets = [("evidence", q, q["evidence"]) for q in qs.values()]
    sets += [("rag", qs[qid], pages) for qid, pages in rag.items() if qid in qs]
    return files, sets


def check(run, files, sets):
    """The dict-mask path with a plain causal mask must match the model's own path."""
    _, q, pages = next(s for s in sets if s[0] == "rag")
    inp = run.inputs([files[p] for p in pages], answer_text(q))
    with torch.no_grad():
        ref = run.model(**inp).logits[0, -1].float()
        mine = run.prefill(inp, isolated=False)[0].logits[0, -1].float()
        iso = run.prefill(inp, isolated=True)[0].logits[0, -1].float()
    seg = run.segments(inp["input_ids"][0])
    print("tokens", inp["input_ids"].shape[1], "pages", len(pages),
          "segment sizes", {int(s): int((seg == s).sum()) for s in seg.unique()})
    print("normal vs model's own path: max diff", float((ref - mine).abs().max()),
          "same top token", bool(ref.argmax() == mine.argmax()))
    print("isolated vs normal: max diff", float((iso - mine).abs().max()),
          "same top token", bool(iso.argmax() == mine.argmax()))
    for iso_mode in (False, True):
        t = time.time()
        print("isolated" if iso_mode else "normal", run.generate([files[p] for p in pages], answer_text(q),
                                                                  iso_mode), f"{time.time() - t:.1f}s")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{DATA}/isolate_pages.jsonl")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    files, sets = load_sets()
    run = Runner()
    if args.check:
        return check(run, files, sets)

    done = set()
    if os.path.exists(args.out):
        done = {(r["set"], r["qid"]) for r in map(json.loads, open(args.out))}
    todo = [s for s in sets if (s[0], s[1]["qid"]) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo)} to run ({len(done)} done)", flush=True)
    t0 = time.time()
    with open(args.out, "a") as f:
        for i, (name, q, pages) in enumerate(todo, 1):
            row = {"set": name, "qid": q["qid"], "pages": pages,
                   "evidence_found": len(set(pages) & set(q["evidence"])), "evidence_total": len(q["evidence"])}
            for mode in ("normal", "isolated"):
                resp, n = run.generate([files[p] for p in pages], answer_text(q), mode == "isolated")
                row[mode] = {"response": resp, "score": run.judge(q, resp)}
            row["tokens"] = n
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i}/{len(todo)} {name} {q['qid']} normal={row['normal']['score']} "
                  f"isolated={row['isolated']['score']} ({time.time() - t0:.0f}s)", flush=True)

    rows = list(map(json.loads, open(args.out)))
    for name in ("evidence", "rag"):
        rs = [r for r in rows if r["set"] == name]
        if not rs:
            continue
        line = {m: f"{sum(r[m]['score'] == 2 for r in rs)}/{len(rs)} right" for m in ("normal", "isolated")}
        line["both_right"] = sum(r["normal"]["score"] == 2 and r["isolated"]["score"] == 2 for r in rs)
        line["only_normal"] = sum(r["normal"]["score"] == 2 and r["isolated"]["score"] != 2 for r in rs)
        line["only_isolated"] = sum(r["normal"]["score"] != 2 and r["isolated"]["score"] == 2 for r in rs)
        print(name, line)


if __name__ == "__main__":
    main()
