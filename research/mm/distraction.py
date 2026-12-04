"""Distraction curve: how much do unneeded pages hurt, by how many and by kind?

The "bigger pile" idea (EXPLAINER.md 3.7, idea 1) keeps a session's earlier
pages and appends new ones, so the prompt start matches and vLLM reuses it.
The cost is pages the question does not need. This measures that cost.

For each of the 59 kept multi-page questions we send its evidence pages plus
N extra pages it does not need, and score the answer as before (0/1/2 judge,
only 2 counts as right). Kinds of extra page:

  unrelated  random pages from other chapters
  far        same chapter, at least 6 pages away from every evidence page
             (same characters, different scene)
  near       same chapter, the pages closest to the evidence (same scene)
  lookalike  same chapter, the pages the search (BM25 over captions) ranks
             highest for this question that are not evidence: what a pile
             built from earlier, related questions fills up with

N = 2, 8, 32 (capped by what the chapter has; the actual count is stored).
Placement: "extras_first" (extras, then the evidence pages: the bigger-pile
shape, old pages first and new at the end) for every N, plus "reading" (all
pages in page order, evidence somewhere inside) at N = 8. N = 0 is the
baseline.

    /root/vllm/bin/python distraction.py --limit 6     # smoke test
    /root/vllm/bin/python distraction.py               # full grid, resumable
"""
import argparse, asyncio, json, os, random, sys
from collections import defaultdict

from openai import AsyncOpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_questions import MODEL, NO_THINK, answer_text, image_parts, judge_text, score_of  # noqa: E402
from page_retriever import PageRetriever  # noqa: E402

DATA = "/root/mm/data"
KINDS = ("unrelated", "far", "near", "lookalike")
NS = (2, 8, 32)
FAR = 6


def extras(kind, n, q, by_ch, pos, retriever):
    ch, ev = q["chapter"], set(q["evidence"])
    rng = random.Random(f"{q['qid']}-{kind}-{n}")
    same = [p for p in by_ch[ch] if p not in ev]
    dist = {p: min(abs(pos[p] - pos[e]) for e in ev) for p in same}
    if kind == "unrelated":
        pool = [p for c, ps in by_ch.items() if c != ch for p in ps]
        return rng.sample(pool, n)
    if kind == "far":
        pool = [p for p in same if dist[p] >= FAR]
        return rng.sample(pool, min(n, len(pool)))
    if kind == "near":
        return sorted(same, key=lambda p: (dist[p], p))[:n]
    hits = retriever.search(q["question"], k=len(by_ch[ch]), chapter=ch)
    return [p for p, _ in hits if p not in ev][:n]


def jobs(qs, by_ch, pos, retriever):
    out = []
    for q in qs:
        ev = sorted(q["evidence"])
        out.append((q, "none", 0, "extras_first", ev, 0))
        for kind in KINDS:
            for n in NS:
                ex = sorted(extras(kind, n, q, by_ch, pos, retriever))
                out.append((q, kind, n, "extras_first", ex + ev, len(ex)))
                if n == 8:
                    out.append((q, kind, n, "reading", sorted(ex + ev), len(ex)))
    return out


async def run_one(client, sem, job, files):
    q, kind, n, place, pages, n_extra = job
    async with sem:
        r = await client.chat.completions.create(
            model=MODEL, temperature=0, max_tokens=120, extra_body=NO_THINK,
            messages=[{"role": "user", "content": image_parts(pages, files) + [
                {"type": "text", "text": answer_text(q)}]}])
        resp = (r.choices[0].message.content or "").strip()
        j = await client.chat.completions.create(
            model=MODEL, temperature=0, max_tokens=3, extra_body=NO_THINK,
            messages=[{"role": "user", "content": judge_text(q, resp)}])
    return {"qid": q["qid"], "kind": kind, "n": n, "placement": place, "n_extra": n_extra,
            "pages": pages, "prompt_tokens": r.usage.prompt_tokens, "response": resp,
            "score": score_of(j.choices[0].message.content)}


def summary(rows):
    by = defaultdict(list)
    for r in rows:
        by[(r["kind"], r["n"], r["placement"])].append(r)
    base = by.get(("none", 0, "extras_first"), [])
    if base:
        print(f"baseline (evidence only): {sum(r['score'] == 2 for r in base)}/{len(base)} right")
    for place in ("extras_first", "reading"):
        print(f"\nplacement: {place}")
        print("kind        " + "".join(f"N={n:<14}" for n in NS))
        for kind in KINDS:
            cells = []
            for n in NS:
                rs = by.get((kind, n, place), [])
                if rs:
                    avg = sum(r["n_extra"] for r in rs) / len(rs)
                    cells.append(f"{sum(r['score'] == 2 for r in rs):>2}/{len(rs)} (~{avg:.0f}pg)  ")
                else:
                    cells.append(" " * 16)
            print(f"{kind:<12}" + "".join(cells))


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{DATA}/distraction.jsonl")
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

    key = lambda r: (r["qid"], r["kind"], r["n"], r["placement"])  # noqa: E731
    done = set()
    if os.path.exists(args.out):
        done = {key(r) for r in map(json.loads, open(args.out))}
    todo = [j for j in jobs(qs, by_ch, pos, retriever)
            if (j[0]["qid"], j[1], j[2], j[3]) not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"{len(todo)} to run ({len(done)} done)", flush=True)

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=1800)
    sem = asyncio.Semaphore(args.concurrency)
    with open(args.out, "a") as f:
        for i, fut in enumerate(asyncio.as_completed([run_one(client, sem, j, files) for j in todo]), 1):
            row = await fut
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
            f.flush()
            if i % 50 == 0 or i == len(todo):
                print(f"{i}/{len(todo)} done", flush=True)
    summary(list(map(json.loads, open(args.out))))


if __name__ == "__main__":
    asyncio.run(main())
