"""Ask the model where new scenes start in each chapter (text only).

The model reads a chapter's page captions in order and writes an outline: one
line per scene with its page range and what happens. The range starts are the
scene breaks. One call per chapter, done once, never sees the questions.
Two variants: "free" (no hint about length) and "hint" (told that most scenes
last 4 to 8 pages).
Output: {variant: {chapter: [page ids]}}, used by block_search.py.

Failed first try: asking only for the start page numbers. The model listed
almost every page as a new scene (thinking off), or thought for minutes.

    /root/vllm/bin/python scene_breaks.py --out /root/mm/data/scene_breaks.json
"""
import argparse, asyncio, json, os, re, sys
from collections import defaultdict

from openai import AsyncOpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_questions import MODEL, NO_THINK  # noqa: E402

ASK = ("\n\nWrite an outline of this chapter as scenes. A scene is a run of pages in a row that show "
       "one continuous event in one place.{hint} Every page belongs to exactly one scene. One line "
       "per scene, in this format:\nPages 3-9: what happens, in a few words")
HINTS = {"free": "", "hint": " Most scenes last 4 to 8 pages."}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", default="/root/mm/data/reverse_captions.jsonl")
    ap.add_argument("--out", required=True)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    args = ap.parse_args()
    by_ch = defaultdict(list)
    for c in sorted(map(json.loads, open(args.captions)), key=lambda c: c["page"]):
        by_ch[c["chapter"]].append(c)
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=1800)

    async def one(ch, name):
        text = ("Below are descriptions of the pages of one chapter of the manga 'Re:Zero - Starting "
                "Life in Another World', in reading order.\n")
        text += "\n".join(f"- Page {int(c['page'].split('_')[1])}: {c['caption']}" for c in by_ch[ch])
        r = await client.chat.completions.create(
            model=MODEL, temperature=0, max_tokens=1500, extra_body=NO_THINK,
            messages=[{"role": "user", "content": text + ASK.format(hint=HINTS[name])}])
        ids = {int(c["page"].split("_")[1]): c["page"] for c in by_ch[ch]}
        starts = re.findall(r"^\W*Pages?\s+(\d+)", r.choices[0].message.content or "", flags=re.M | re.I)
        pages = sorted({ids[int(m)] for m in starts if int(m) in ids})
        print(name, ch, f"{len(by_ch[ch])} pages, {len(pages)} scenes,", r.choices[0].finish_reason,
              [int(p.split("_")[1]) for p in pages], flush=True)
        return ch, pages

    jobs = await asyncio.gather(*[one(ch, name) for name in HINTS for ch in sorted(by_ch)])
    n = len(by_ch)
    out = {name: dict(jobs[i * n:(i + 1) * n]) for i, name in enumerate(HINTS)}
    json.dump(out, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    asyncio.run(main())
