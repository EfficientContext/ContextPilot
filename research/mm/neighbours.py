"""Neighbour fetching for RAG: does adding the pages next to each search hit
find the evidence more often, and does that beat simply fetching more hits?

Earlier (reverse-2026-11-25.md) plain top-4 search found all evidence pages
for only 20 of 59 questions, and most evidence sits 1 or 2 pages from a hit.
The distraction test (distraction-2026-11-29.md) showed that pages right next
to the evidence cost little accuracy. So: fetch each hit plus its neighbours.

For each of the 59 kept multi-page questions, pick pages one of these ways
(search = BM25 over captions, inside the question's chapter):

  evidence     only the pages that hold the answer (upper bound)
  topK         the K best search hits (K = 2, 4, 8, 12)
  topK+nbW     the K best hits plus every page within W pages of a hit,
               same chapter (K=2,W=1 / K=4,W=1 / K=2,W=2)
  chapter      every page of the chapter (the "one long prompt" setup)

Pages always go in reading order. Same answer prompt and 0/1/2 judge as the
other tests (only 2 counts as right). We store page count, whether every
evidence page was fetched, prompt tokens and cached tokens.

The fair comparison is at equal page count: topK+nbW sends more pages than
topK, so compare it with the plain topK that sends about as many.

    /root/vllm/bin/python neighbours.py --limit 6     # smoke test
    /root/vllm/bin/python neighbours.py               # full grid, resumable
"""
import argparse, asyncio, json, os, sys
from collections import defaultdict

from openai import AsyncOpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_questions import MODEL, NO_THINK, answer_text, image_parts, judge_text, score_of  # noqa: E402
from page_retriever import PageRetriever  # noqa: E402

DATA = "/root/mm/data"
# (name, K, W); K=None means no search
CONDS = [("evidence", None, 0), ("top2", 2, 0), ("top4", 4, 0), ("top8", 8, 0), ("top12", 12, 0),
         ("top2+nb1", 2, 1), ("top4+nb1", 4, 1), ("top2+nb2", 2, 2), ("chapter", None, 0)]


def pick(cond, k, w, q, by_ch, pos, retriever):
    ch = by_ch[q["chapter"]]
    if cond == "evidence":
        return sorted(q["evidence"])
    if cond == "chapter":
        return list(ch)
    hits = [p for p, _ in retriever.search(q["question"], k=k, chapter=q["chapter"])]
    out = set(hits)
    for h in hits:
        i = pos[h]
        out.update(ch[max(0, i - w):i + w + 1])
    return sorted(out)


async def run_one(client, sem, q, cond, pages, files):
    async with sem:
        r = await client.chat.completions.create(
            model=MODEL, temperature=0, max_tokens=120, extra_body=NO_THINK,
            messages=[{"role": "user", "content": image_parts(pages, files) + [
                {"type": "text", "text": answer_text(q)}]}])
        resp = (r.choices[0].message.content or "").strip()
        j = await client.chat.completions.create(
            model=MODEL, temperature=0, max_tokens=3, extra_body=NO_THINK,
            messages=[{"role": "user", "content": judge_text(q, resp)}])
    det = getattr(r.usage, "prompt_tokens_details", None)
    ev = set(q["evidence"])
    return {"qid": q["qid"], "cond": cond, "pages": pages, "n_pages": len(pages),
            "ev_found": len(ev & set(pages)), "ev_total": len(ev), "all_ev": ev <= set(pages),
            "prompt_tokens": r.usage.prompt_tokens,
            "cached_tokens": (det.cached_tokens if det else None) or 0,
            "response": resp, "score": score_of(j.choices[0].message.content)}


def summary(rows):
    by = defaultdict(list)
    for r in rows:
        by[r["cond"]].append(r)
    print(f"{'condition':<12}{'pages':>7}{'all evidence':>14}{'right':>8}"
          f"{'right | all ev':>16}{'right | missing':>17}")
    for cond, _, _ in CONDS:
        rs = by.get(cond)
        if not rs:
            continue
        pg = sum(r["n_pages"] for r in rs) / len(rs)
        full = [r for r in rs if r["all_ev"]]
        miss = [r for r in rs if not r["all_ev"]]
        ok = lambda xs: sum(r["score"] == 2 for r in xs)  # noqa: E731
        print(f"{cond:<12}{pg:>7.1f}{len(full):>8}/{len(rs):<5}{ok(rs):>5}/{len(rs):<3}"
              f"{ok(full):>10}/{len(full):<5}{ok(miss):>11}/{len(miss):<5}")


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{DATA}/neighbours.jsonl")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--concurrency", type=int, default=16)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    args = ap.parse_args()

    caps = [json.loads(l) for l in open(f"{DATA}/reverse_captions.jsonl")]
    files = {c["page"]: c["file"] for c in caps}
    by_ch = defaultdict(list)
    for c in sorted(caps, key=lambda c: c["page"]):
        by_ch[c["chapter"]].append(c["page"])
    pos = {p: i for ps in by_ch.values() for i, p in enumerate(ps)}
    retriever = PageRetriever.from_jsonl(f"{DATA}/reverse_captions.jsonl", use_labels=True)
    qs = [q for q in map(json.loads, open(f"{DATA}/reverse_questions_checked.jsonl")) if q["multi_page"]]

    done = set()
    if os.path.exists(args.out):
        done = {(r["qid"], r["cond"]) for r in map(json.loads, open(args.out))}
    todo = [(q, c, pick(c, k, w, q, by_ch, pos, retriever))
            for q in qs for c, k, w in CONDS if (q["qid"], c) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo)} to run ({len(done)} done)", flush=True)

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=1800)
    sem = asyncio.Semaphore(args.concurrency)
    with open(args.out, "a") as f:
        futs = [run_one(client, sem, q, c, pages, files) for q, c, pages in todo]
        for i, fut in enumerate(asyncio.as_completed(futs), 1):
            f.write(json.dumps(await fut, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} done", flush=True)
    summary(list(map(json.loads, open(args.out))))


if __name__ == "__main__":
    asyncio.run(main())
