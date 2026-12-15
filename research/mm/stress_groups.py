"""Stress test for fixed page groups (page-groups-2026-12-08.md).

That test asked 10 questions about one chapter in a row, which suits the
cache. Here the 59 questions come in one shuffled stream that mixes all 11
chapters, so a question's earlier "scene mates" may be far back and pushed out
of the cache. Three things vary:

  pick         nb1     top 4 hits + 1 page each side (no groups)
               g6      top 2 hits, fixed groups of 6 (pages 1-6, 7-12, ...)
               h6      top 2 hits, half-step groups of 6: windows of 6 pages
                       starting every 3 pages; each hit takes the window it
                       sits most centrally in, so a scene is cut less often.
                       Windows are still fixed, so prompts still repeat.
               ms1/ms2 the 1 or 2 best groups by model search
                       (model_search.py; reads data/model_search.jsonl)
  concurrency  1 (one request at a time) or N in flight (users at once; a
               request can arrive before the one it would reuse is done)

Page order is always "extend": start with the longest earlier prompt whose
pages are all in this fetch, same order, then new pages in reading order.

  --simulate   no GPU: share of pages reusable with an unlimited cache and
               with an LRU cache of --cache-tokens (vLLM reports 177k tokens)
  (default)    real run: streaming requests, records cached tokens, time to
               first token, answer and 0/1/2 judge score

    python stress_groups.py --simulate
    /root/vllm/bin/python stress_groups.py --pick g6 --concurrency 8
"""
import argparse, asyncio, json, os, random, sys, time, uuid
from collections import OrderedDict, defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from page_retriever import PageRetriever  # noqa: E402

DATA = "/root/mm/data"
PAGE_TOKENS = 1150
PICKS = {"nb1": (4, "nb", 1), "g6": (2, "group", 6), "h6": (2, "half", 6),
         "ms1": (1, "model", 6), "ms2": (2, "model", 6)}
_MODEL_RANK = {}


def model_groups(qid, n, data):
    if not _MODEL_RANK:
        for l in open(f"{data}/model_search.jsonl"):
            r = json.loads(l)
            _MODEL_RANK[r["qid"]] = [tuple(g) for g in r["ranked_groups"]]
    return _MODEL_RANK[qid][:n]


def windows_for(i, kind, size):
    """Positions (in chapter order) of the window a hit at position i takes."""
    if kind == "nb":
        return range(i - size, i + size + 1)
    if kind == "group":
        s = (i // size) * size
        return range(s, s + size)
    step = size // 2
    starts = {max(0, (i // step) * step - step), (i // step) * step}
    s = min(starts, key=lambda s: (abs(s + (size - 1) / 2 - i), s))
    return range(s, s + size)


def pick_pages(q, pick, retriever, by_ch, pos, data=DATA):
    k, kind, size = PICKS[pick]
    ch = by_ch[q["chapter"]]
    if kind == "model":
        return {p for _, gi in model_groups(q["qid"], k, data) for p in ch[gi * size:(gi + 1) * size]}
    out = set()
    for h, _ in retriever.search(q["question"], k=k, chapter=q["chapter"]):
        out.add(h)
        out.update(ch[j] for j in windows_for(pos[h], kind, size) if 0 <= j < len(ch))
    return out


def extend_order(pages, earlier):
    fits = [e for e in earlier if set(e) <= pages]
    base = max(fits, key=len) if fits else []
    return list(base) + sorted(p for p in pages if p not in base)


def build(qs, pick, retriever, by_ch, pos, data=DATA):
    """-> list of (question, ordered pages); earlier prompts of any chapter count."""
    earlier, out = [], []
    for q in qs:
        pages = extend_order(pick_pages(q, pick, retriever, by_ch, pos, data), earlier)
        earlier.append(pages)
        out.append((q, pages))
    return out


def simulate(prompts, cache_tokens):
    """Strict reuse (an earlier prompt's whole page list at the start), with an
    unlimited cache and with an LRU cache holding cache_tokens."""
    sent = free = lru_hit = 0
    lru = OrderedDict()  # tuple(pages) -> tokens
    for _, pages in prompts:
        sent += len(pages)
        free += max([len(e) for e in lru_all(prompts, pages)] or [0])
        hits = [e for e in lru if list(e) == pages[:len(e)]]
        best = max(hits, key=len) if hits else ()
        lru_hit += len(best)
        if best:
            lru.move_to_end(best)
        lru[tuple(pages)] = len(pages) * PAGE_TOKENS
        while sum(lru.values()) > cache_tokens:
            lru.popitem(last=False)
    return sent, free, lru_hit


def lru_all(prompts, pages):
    out = []
    for _, e in prompts:
        if e is pages:
            break
        if e == pages[:len(e)]:
            out.append(e)
    return out


async def run(prompts, files, args):
    import base64
    from openai import AsyncOpenAI
    from check_questions import MODEL, NO_THINK, answer_text, judge_text, score_of
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=1800)
    sem = asyncio.Semaphore(args.concurrency)
    tag = uuid.uuid4().hex[:8]

    async def one(i, q, pages):
        content = [{"type": "text", "text": f"[run {tag}] Pages from the manga Re:Zero follow."}]
        content += [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," +
                     base64.b64encode(open(files[p], "rb").read()).decode()}} for p in pages]
        content.append({"type": "text", "text": answer_text(q)})
        async with sem:
            t0 = time.time()
            ttft, text, usage = None, [], None
            stream = await client.chat.completions.create(
                model=MODEL, temperature=0, max_tokens=120, extra_body=NO_THINK, stream=True,
                stream_options={"include_usage": True},
                messages=[{"role": "user", "content": content}])
            async for ch in stream:
                if ch.choices and ch.choices[0].delta.content:
                    ttft = ttft or time.time() - t0
                    text.append(ch.choices[0].delta.content)
                if ch.usage:
                    usage = ch.usage
            resp = "".join(text).strip()
            j = await client.chat.completions.create(
                model=MODEL, temperature=0, max_tokens=3, extra_body=NO_THINK,
                messages=[{"role": "user", "content": judge_text(q, resp)}])
        det = getattr(usage, "prompt_tokens_details", None)
        ev = set(q["evidence"])
        return {"i": i, "qid": q["qid"], "chapter": q["chapter"], "pick": args.pick,
                "concurrency": args.concurrency, "pages": pages,
                "prompt_tokens": usage.prompt_tokens,
                "cached_tokens": (det.cached_tokens if det else None) or 0,
                "ttft_s": round(ttft or 0, 3), "all_ev": ev <= set(pages),
                "response": resp, "score": score_of(j.choices[0].message.content)}

    rows = []
    with open(args.out, "a") as f:
        # Requests start in stream order; with concurrency 1 each waits for the last.
        # Tasks are created in order and the semaphore is first come, first served.
        tasks = [asyncio.create_task(one(i, q, p)) for i, (q, p) in enumerate(prompts)]
        for fut in asyncio.as_completed(tasks):
            r = await fut
            rows.append(r)
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
            f.flush()
    pt = sum(r["prompt_tokens"] for r in rows)
    print(f"pick={args.pick} concurrency={args.concurrency}: "
          f"pages/q {sum(len(r['pages']) for r in rows) / len(rows):.1f}, "
          f"cached {100 * sum(r['cached_tokens'] for r in rows) / pt:.0f}% of {pt} tokens, "
          f"mean TTFT {sum(r['ttft_s'] for r in rows) / len(rows):.2f}s, "
          f"all evidence {sum(r['all_ev'] for r in rows)}/{len(rows)}, "
          f"right {sum(r['score'] == 2 for r in rows)}/{len(rows)}", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=DATA)
    ap.add_argument("--pick", choices=list(PICKS), default="g6")
    ap.add_argument("--concurrency", type=int, default=1)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--simulate", action="store_true")
    ap.add_argument("--cache-tokens", type=int, default=177_000)
    ap.add_argument("--out", default=None)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    args = ap.parse_args()

    caps = [json.loads(l) for l in open(f"{args.data}/reverse_captions.jsonl")]
    files = {c["page"]: c["file"] for c in caps}
    by_ch = defaultdict(list)
    for c in sorted(caps, key=lambda c: c["page"]):
        by_ch[c["chapter"]].append(c["page"])
    pos = {p: i for ps in by_ch.values() for i, p in enumerate(ps)}
    retriever = PageRetriever.from_jsonl(f"{args.data}/reverse_captions.jsonl", use_labels=True)
    qs = [q for q in map(json.loads, open(f"{args.data}/reverse_questions_checked.jsonl")) if q["multi_page"]]
    qs.sort(key=lambda q: q["qid"])
    random.Random(args.seed).shuffle(qs)

    if args.simulate:
        by_chapter = sorted(qs, key=lambda q: (q["chapter"], qs.index(q)))
        print(f"{'pick':<6}{'stream':<10}{'pages/q':>8}{'unlimited':>11}{'LRU ' + str(args.cache_tokens // 1000) + 'k':>10}")
        for pick in PICKS:
            for name, stream in (("chapters", by_chapter), ("mixed", qs)):
                sent, free, lru = simulate(build(stream, pick, retriever, by_ch, pos, args.data), args.cache_tokens)
                print(f"{pick:<6}{name:<10}{sent / len(stream):>8.1f}{100 * free / sent:>10.0f}%{100 * lru / sent:>9.0f}%")
        return
    args.out = args.out or f"{args.data}/stress_{args.pick}_c{args.concurrency}.jsonl"
    asyncio.run(run(build(qs, args.pick, retriever, by_ch, pos, args.data), files, args))


if __name__ == "__main__":
    main()
