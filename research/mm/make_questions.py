"""Write multi-page questions for Re:Verse with Qwen.

Re:Verse has no question set, so we make one. We show Qwen a window of
consecutive pages (as images, each labelled "Page N") and ask it for
multiple-choice questions that can only be answered by combining what is shown
on two or more of those pages. Each question records which pages hold the
evidence. Windows overlap, so nearby questions share pages (like real readers
asking about the same part of a chapter).

The questions are only candidates. check_questions.py then keeps the ones that
really need several pages.

    /root/vllm/bin/python make_questions.py --out /root/mm/data/reverse_questions_raw.jsonl
Resumes: windows already in --out are skipped.
"""
import argparse, asyncio, base64, glob, json, os, re

from openai import AsyncOpenAI

MODEL = "Qwen/Qwen3.8-27B-FP8"
DATA = "/root/mm/data/reverse/data"
CAPTIONS = "/root/mm/data/reverse_captions.jsonl"

PROMPT = """These are {n} consecutive pages from chapter {chapter} of the manga 'Re:Zero - Starting Life in Another World', labelled Page 1 to Page {n} in reading order.
Characters marked on each page by the dataset: {who}

Write {q} multiple-choice questions about these pages. Rules:
- Each question must need information from AT LEAST TWO different pages to answer. A reader who sees only one of the pages must not be able to answer it. Good kinds: what happened before or after something, why something happens (cause on one page, effect on another), how something changes, who did what across a scene, counting or comparing across pages, connecting dialogue on one page to an action on another.
- The answer must be visible in the pages (art or speech bubbles). Do not rely on knowing the story from elsewhere.
- Name characters, objects and places so the question can be found by search. Never mention page numbers in the question or options.
- 4 options, exactly one correct, wrong options plausible.

Reply with JSON only, a list of objects:
[{{"question": "...", "options": ["...", "...", "...", "..."], "answer": 0, "evidence_pages": [2, 5], "why": "one sentence: what each evidence page shows"}}]
"answer" is the index (0-3) of the correct option. "evidence_pages" are Page numbers from this window."""


def windows(pages, size, stride):
    """Overlapping windows over one chapter's sorted page ids."""
    if len(pages) <= size:
        return [pages]
    starts = list(range(0, len(pages) - size + 1, stride))
    if starts[-1] != len(pages) - size:
        starts.append(len(pages) - size)
    return [pages[s:s + size] for s in starts]


def parse_json_list(text):
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S)
    m = re.search(r"\[.*\]", text, flags=re.S)
    if not m:
        return []
    try:
        items = json.loads(m.group(0))
    except json.JSONDecodeError:
        return []
    return [x for x in items if isinstance(x, dict)]


def valid(item, n):
    try:
        ev = sorted({int(p) for p in item["evidence_pages"]})
        return (isinstance(item["question"], str) and len(item["options"]) == 4
                and int(item["answer"]) in range(4) and len(ev) >= 2
                and all(1 <= p <= n for p in ev))
    except (KeyError, TypeError, ValueError):
        return False


async def make(client, sem, chapter, win, caps, q, thinking):
    content = []
    for i, p in enumerate(win, 1):
        b64 = base64.b64encode(open(caps[p]["file"], "rb").read()).decode()
        content.append({"type": "text", "text": f"Page {i}:"})
        content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
    who = "; ".join(f"Page {i}: {', '.join(caps[p]['labels']) or 'none'}" for i, p in enumerate(win, 1))
    content.append({"type": "text", "text": PROMPT.format(n=len(win), chapter=int(chapter), who=who, q=q)})
    async with sem:
        r = await client.chat.completions.create(
            model=MODEL, temperature=0.6, top_p=0.95, max_tokens=20000,
            messages=[{"role": "user", "content": content}],
            extra_body={"chat_template_kwargs": {"enable_thinking": thinking}})
    raw = r.choices[0].message.content or ""
    out = []
    for item in parse_json_list(raw):
        if not valid(item, len(win)):
            continue
        ev = sorted({int(p) for p in item["evidence_pages"]})
        out.append({"chapter": chapter, "window": win, "question": item["question"].strip(),
                    "options": [str(o).strip() for o in item["options"]],
                    "answer": int(item["answer"]),
                    "evidence": [win[p - 1] for p in ev], "why": item.get("why", "")})
    return {"chapter": chapter, "window": win, "items": out, "n_raw": len(parse_json_list(raw)),
            "completion_tokens": r.usage.completion_tokens}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--size", type=int, default=8, help="pages per window")
    ap.add_argument("--stride", type=int, default=4)
    ap.add_argument("--per-window", type=int, default=5)
    ap.add_argument("--no-thinking", action="store_true")
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    args = ap.parse_args()

    caps = {json.loads(l)["page"]: json.loads(l) for l in open(CAPTIONS)}
    by_ch = {}
    for p in sorted(caps):
        by_ch.setdefault(caps[p]["chapter"], []).append(p)
    jobs = [(ch, w) for ch in sorted(by_ch) for w in windows(by_ch[ch], args.size, args.stride)]
    done = set()
    if os.path.exists(args.out):
        done = {tuple(json.loads(l)["window"]) for l in open(args.out)}
    jobs = [j for j in jobs if tuple(j[1]) not in done]
    print(f"{len(jobs)} windows to do ({len(done)} done)", flush=True)

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=1800)
    sem = asyncio.Semaphore(args.concurrency)
    total = 0
    with open(args.out, "a") as f:
        tasks = [make(client, sem, ch, w, caps, args.per_window, not args.no_thinking) for ch, w in jobs]
        for n, fut in enumerate(asyncio.as_completed(tasks), 1):
            try:
                rec = await fut
            except Exception as e:  # one bad window should not stop the run
                print(f"window failed: {e}", flush=True)
                continue
            total += len(rec["items"])
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
            f.flush()
            print(f"{n}/{len(jobs)} windows, {total} questions so far", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
