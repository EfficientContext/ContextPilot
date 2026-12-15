"""Crop blank borders off manga pages: fewer image tokens, same answers?

About 20% of a page's image tokens are plain blank (region-2026-11-25 numbers
in reverse-2026-11-25.md), much of it the white or black margin around the
panels. The model turns every 32 x 32 pixel square into one token, so cutting
the margin cuts tokens before the model sees them. No model change needed.

How a border is found: walk in from each edge and drop rows / columns that are
flat (almost every pixel within a few levels of the strip's own colour, and
that colour near white or near black). A small pad is kept so panel lines are
not touched. Only the outer border can go; blank space inside the page stays.

    /root/vllm/bin/python crop_pages.py prepare          # write cropped pages + token counts
    /root/vllm/bin/python crop_pages.py run --variant orig --set evidence
    /root/vllm/bin/python crop_pages.py run --variant crop --set evidence

Sets: "evidence" (only the pages that hold the answer) and "ms2" (model-search
2 groups, from data/model_search.jsonl). Requests go one at a time, streamed,
so time to first token is comparable; each run gets its own tag.
"""
import argparse, base64, io, json, os, sys, time, uuid

import numpy as np
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

DATA = "/root/mm/data"
OUT = f"{DATA}/cropped"
PAD = 8          # pixels of border kept on each cropped side
TOL = 12         # a strip is flat if 99.5% of its pixels are within TOL of its median
EDGE = 40        # ... and that median is <= EDGE (black) or >= 255 - EDGE (white)


def flat(strip):
    med = np.median(strip)
    if EDGE < med < 255 - EDGE:
        return False
    return np.mean(np.abs(strip.astype(np.int16) - med) <= TOL) >= 0.995


def crop_box(gray):
    h, w = gray.shape
    top = 0
    while top < h - 1 and flat(gray[top]):
        top += 1
    bot = h
    while bot > top + 1 and flat(gray[bot - 1]):
        bot -= 1
    left = 0
    while left < w - 1 and flat(gray[top:bot, left]):
        left += 1
    right = w
    while right > left + 1 and flat(gray[top:bot, right - 1]):
        right -= 1
    return (max(0, left - PAD), max(0, top - PAD), min(w, right + PAD), min(h, bot + PAD))


def tokens(w, h):
    from transformers.models.qwen2_vl.image_processing_qwen2_vl import smart_resize
    rh, rw = smart_resize(h, w, factor=32, min_pixels=65536, max_pixels=16777216)
    return (rh // 32) * (rw // 32)


def prepare():
    os.makedirs(OUT, exist_ok=True)
    caps = [json.loads(l) for l in open(f"{DATA}/reverse_captions.jsonl")]
    rows = []
    for c in caps:
        img = Image.open(c["file"]).convert("RGB")
        box = crop_box(np.asarray(img.convert("L")))
        out = f"{OUT}/{c['page']}.jpg"
        img.crop(box).save(out, quality=95)
        w, h = img.size
        cw, ch = box[2] - box[0], box[3] - box[1]
        rows.append({"page": c["page"], "file": out, "size": [w, h], "crop": [cw, ch], "box": box,
                     "tokens": tokens(w, h), "crop_tokens": tokens(cw, ch)})
    json.dump(rows, open(f"{OUT}/index.json", "w"))
    t, ct = sum(r["tokens"] for r in rows), sum(r["crop_tokens"] for r in rows)
    cut = sorted(1 - r["crop_tokens"] / r["tokens"] for r in rows)
    print(f"{len(rows)} pages: {t} -> {ct} image tokens ({100 * (1 - ct / t):.1f}% fewer); "
          f"per page median {100 * cut[len(cut) // 2]:.0f}%, max {100 * cut[-1]:.0f}%, "
          f"pages with nothing cropped {sum(c < 0.005 for c in cut)}")


def page_sets(name, qs, by_ch):
    if name == "evidence":
        return {q["qid"]: sorted(q["evidence"]) for q in qs}
    ranks = {json.loads(l)["qid"]: json.loads(l)["ranked_groups"] for l in open(f"{DATA}/model_search.jsonl")}
    return {q["qid"]: sorted(p for _, gi in ranks[q["qid"]][:2] for p in by_ch[q["chapter"]][gi * 6:(gi + 1) * 6])
            for q in qs}


def run(args):
    from openai import OpenAI
    from check_questions import MODEL, NO_THINK, answer_text, judge_text, score_of
    caps = [json.loads(l) for l in open(f"{DATA}/reverse_captions.jsonl")]
    by_ch = {}
    for c in sorted(caps, key=lambda c: c["page"]):
        by_ch.setdefault(c["chapter"], []).append(c["page"])
    files = ({c["page"]: c["file"] for c in caps} if args.variant == "orig"
             else {r["page"]: r["file"] for r in json.load(open(f"{OUT}/index.json"))})
    qs = [q for q in map(json.loads, open(f"{DATA}/reverse_questions_checked.jsonl")) if q["multi_page"]]
    sets = page_sets(args.set, qs, by_ch)
    client, tag, rows = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=1800), uuid.uuid4().hex[:8], []
    for q in qs:
        content = [{"type": "text", "text": f"[run {tag}] Pages from the manga follow."}]
        content += [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                     base64.b64encode(open(files[p], "rb").read()).decode()}} for p in sets[q["qid"]]]
        content.append({"type": "text", "text": answer_text(q)})
        t0, ttft, text, usage = time.time(), None, [], None
        for ch in client.chat.completions.create(model=MODEL, temperature=0, max_tokens=120, extra_body=NO_THINK,
                                                 stream=True, stream_options={"include_usage": True},
                                                 messages=[{"role": "user", "content": content}]):
            if ch.choices and ch.choices[0].delta.content:
                ttft = ttft or time.time() - t0
                text.append(ch.choices[0].delta.content)
            if ch.usage:
                usage = ch.usage
        resp = "".join(text).strip()
        j = client.chat.completions.create(model=MODEL, temperature=0, max_tokens=3, extra_body=NO_THINK,
                                           messages=[{"role": "user", "content": judge_text(q, resp)}])
        det = usage.prompt_tokens_details
        rows.append({"qid": q["qid"], "set": args.set, "variant": args.variant, "pages": sets[q["qid"]],
                     "prompt_tokens": usage.prompt_tokens, "cached_tokens": (det.cached_tokens if det else 0) or 0,
                     "ttft_s": round(ttft or 0, 3), "response": resp,
                     "score": score_of(j.choices[0].message.content)})
    with open(f"{DATA}/crop_{args.set}_{args.variant}.jsonl", "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    n = len(rows)
    print(f"{args.set} {args.variant}: prompt tokens {sum(r['prompt_tokens'] for r in rows) / n:.0f}/q, "
          f"cached {sum(r['cached_tokens'] for r in rows) / n:.0f}/q, mean TTFT "
          f"{sum(r['ttft_s'] for r in rows) / n:.2f}s, right {sum(r['score'] == 2 for r in rows)}/{n}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("prepare", "run"))
    ap.add_argument("--variant", choices=("orig", "crop"), default="crop")
    ap.add_argument("--set", choices=("evidence", "ms2"), default="evidence")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    args = ap.parse_args()
    prepare() if args.cmd == "prepare" else run(args)


if __name__ == "__main__":
    main()
