"""Repair test: how much accuracy comes back if a few tokens per page are re-read?

Follows isolate_pages.py (Reader A pages read on their own: 50 -> 28 of 59).
This copies how a real page store with a repair step (CacheBlend-style) would
fill Reader A's notes (the K and V of the 16 full-attention layers):

  1. isolated pass: read with each page on its own, keep every K and V
  2. pick a share of each page's tokens to repair
  3. final pass: read normally, but for every page token NOT picked, swap in
     its K and V from the isolated pass, at every Reader A layer. Picked tokens
     keep the K and V they get with all pages in view.
  4. answer from that, then judge as before

The swap happens on the k_proj / v_proj outputs, before the norm and the
position rotation, which are per token, so it equals swapping the stored notes.
Reader B is unchanged, as in isolate_pages.py.

Settings (share of each page's tokens repaired, and how they are picked):
  swap0    0%, nothing repaired: the no-repair baseline under this method
  dev15    15%, the tokens whose notes change most when other pages are in
           view, measured at the first Reader A layer (as CacheBlend does)
  rand15   15%, picked at random (is the clever pick needed?)
  dev30    30%, picked as dev15
  dev50    50%, picked as dev15

Only the evidence-pages set (59 questions), where the drop was clear.

    /root/vllm/bin/python repair_pages.py --check
    /root/vllm/bin/python repair_pages.py            # all settings, resumable
"""
import argparse, json, os, sys, time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from isolate_pages import DATA, Runner, load_sets  # noqa: E402  (sets env vars, patches FP8)
from check_questions import answer_text  # noqa: E402

import torch  # noqa: E402

SETTINGS = [("swap0", 0.0, None), ("dev15", 0.15, "dev"), ("rand15", 0.15, "rand"), ("dev30", 0.30, "dev"),
            ("dev50", 0.50, "dev")]


class KVSwap:
    """Forward hooks on k_proj / v_proj of the full-attention layers."""

    def __init__(self, run):
        self.layers = [i for i, t in enumerate(run.model.config.text_config.layer_types)
                       if t == "full_attention"]
        self.mode, self.n, self.store, self.swap = None, 0, {}, None
        for i in self.layers:
            attn = run.model.model.language_model.layers[i].self_attn
            for name in ("k_proj", "v_proj"):
                getattr(attn, name).register_forward_hook(self._hook(i, name))

    def _hook(self, i, name):
        def f(mod, inp, out):
            if self.mode is None or out.shape[1] != self.n:
                return None  # decode steps and the judge are untouched
            if self.mode.startswith("record"):
                self.store[(self.mode, i, name)] = out.detach().clone()
                return None
            out = out.clone()
            out[:, self.swap] = self.store[("record_iso", i, name)][:, self.swap]
            return out
        return f


@torch.no_grad()
def answer(run, kv, images, text, frac, pick, seed=0, max_new=120):
    inp = run.inputs(images, text)
    ids = inp["input_ids"][0]
    kv.n = len(ids)
    kv.store = {}
    seg = run.segments(ids)
    page_tok = seg > 0

    kv.mode = "record_iso"
    run.prefill(inp, isolated=True)
    repaired = torch.zeros_like(page_tok)
    if frac > 0:
        if pick == "dev":
            kv.mode = "record_norm"
            run.prefill(inp, isolated=False)
            first = kv.layers[0]
            dev = sum((kv.store[("record_norm", first, n)] - kv.store[("record_iso", first, n)])[0].float()
                      .norm(dim=-1) for n in ("k_proj", "v_proj"))
        else:
            g = torch.Generator(device="cpu").manual_seed(seed)
            dev = torch.rand(len(ids), generator=g).to(ids.device)
        for p in seg.unique().tolist():
            if p <= 0:
                continue
            idx = (seg == p).nonzero().flatten()
            k = round(frac * len(idx))
            repaired[idx[dev[idx].topk(k).indices]] = True
    kv.swap = page_tok & ~repaired
    kv.mode = "swap"
    out, delta = run.prefill(inp, isolated=False)
    kv.mode = None

    n, cache, toks = len(ids), out.past_key_values, []
    nxt = out.logits[0, -1].argmax()
    for step in range(max_new):
        if int(nxt) in run.eos:
            break
        toks.append(int(nxt))
        p = torch.full((3, 1, 1), n + step + delta, device="cuda")
        out = run.model(input_ids=nxt.view(1, 1), position_ids=p, past_key_values=cache, use_cache=True)
        cache, nxt = out.past_key_values, out.logits[0, -1].argmax()
    resp = run.proc.tokenizer.decode(toks, skip_special_tokens=True).strip()
    return resp, int(repaired.sum()), int(page_tok.sum())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{DATA}/repair_pages.jsonl")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--settings", default=",".join(s[0] for s in SETTINGS))
    args = ap.parse_args()
    files, sets = load_sets()
    sets = [s for s in sets if s[0] == "evidence"]
    run = Runner()
    kv = KVSwap(run)
    settings = [s for s in SETTINGS if s[0] in args.settings.split(",")]

    if args.check:
        _, q, pages = sets[0]
        imgs = [files[p] for p in pages]
        print("qid", q["qid"], "reference:", q["reference"])
        print("plain normal  :", run.generate(imgs, answer_text(q), False)[0])
        print("plain isolated:", run.generate(imgs, answer_text(q), True)[0])
        for name, frac, pick in [("swap0", 0, None), ("all", 1.0, "rand"), ("dev15", 0.15, "dev")]:
            t = time.time()
            r = answer(run, kv, imgs, answer_text(q), frac, pick)
            print(f"{name:14s}:", r, f"{time.time() - t:.1f}s")
        return

    done = set()
    if os.path.exists(args.out):
        done = {(r["setting"], r["qid"]) for r in map(json.loads, open(args.out))}
    todo = [(s, q, pages) for s in settings for _, q, pages in sets if (s[0], q["qid"]) not in done]
    print(f"{len(todo)} to run ({len(done)} done)", flush=True)
    t0 = time.time()
    with open(args.out, "a") as f:
        for i, ((name, frac, pick), q, pages) in enumerate(todo, 1):
            resp, nrep, npage = answer(run, kv, [files[p] for p in pages], answer_text(q), frac, pick)
            row = {"setting": name, "qid": q["qid"], "frac": frac, "pick": pick, "repaired": nrep,
                   "page_tokens": npage, "response": resp, "score": run.judge(q, resp)}
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{i}/{len(todo)} {name} {q['qid']} score={row['score']} ({time.time() - t0:.0f}s)", flush=True)

    rows = list(map(json.loads, open(args.out)))
    for name, _, _ in SETTINGS:
        rs = [r for r in rows if r["setting"] == name]
        if rs:
            print(name, f"{sum(r['score'] == 2 for r in rs)}/{len(rs)} right", flush=True)


if __name__ == "__main__":
    main()
