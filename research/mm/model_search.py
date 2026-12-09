"""Model search: let the model itself rank a chapter's page groups.

Word matching (BM25) cannot tell the groups apart because the captions often
lack the question's words (group-search-2026-12-09.md). Here the model reads
every page caption of the chapter (text only, no images) and names the pages
needed for the question, most important first. Groups are ranked by the
first page named in them; groups the model did not name follow in BM25 order
(the "top2" group score). Recall at 1, 2 and 3 groups comes from one call.
(Asking for group numbers failed: the model answered with page numbers.)

The group list comes first and the question last, so all questions about the
same chapter share the list as a prompt prefix (cacheable).

    /root/vllm/bin/python model_search.py                 # recall table
"""
import argparse, asyncio, json, os, re, sys, time

from openai import AsyncOpenAI

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from check_questions import MODEL, NO_THINK  # noqa: E402
from group_search import GroupSearch  # noqa: E402

DATA = "/root/mm/data"


def group_list(gs, chapter, caps):
    groups = sorted(g for g in gs.pages_of if g[0] == chapter)
    lines = ["Below are descriptions of the pages of one chapter of the manga "
             "'Re:Zero - Starting Life in Another World', in reading order."]
    for g in groups:
        for p in gs.pages_of[g]:
            lines.append(f"- Page {int(p.split('_')[1])}: {caps[p]}")
    return groups, "\n".join(lines)


def ask_text(question):
    return (f"\n\nQuestion: {question}\n\nWhich pages show the information needed to answer "
            "this question? List up to 4 page numbers, most important first. Reply with the "
            "page numbers only, separated by commas.")


def parse_rank(text, chapter, gs, fallback):
    """Page numbers in the reply -> groups in order of first mention, then fallback."""
    out = []
    for m in re.findall(r"\d+", text or ""):
        g = gs.group_of.get(f"{chapter}_{int(m):04d}")
        if g and g not in out:
            out.append(g)
    return out + [g for g in fallback if g not in out]


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=f"{DATA}/model_search.jsonl")
    ap.add_argument("--concurrency", type=int, default=8)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    args = ap.parse_args()
    gs = GroupSearch(f"{DATA}/reverse_captions.jsonl")
    caps = {json.loads(l)["page"]: json.loads(l)["caption"] for l in open(f"{DATA}/reverse_captions.jsonl")}
    qs = [q for q in map(json.loads, open(f"{DATA}/reverse_questions_checked.jsonl")) if q["multi_page"]]
    lists = {ch: group_list(gs, ch, caps) for ch in {q["chapter"] for q in qs}}
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=600)
    sem = asyncio.Semaphore(args.concurrency)

    async def one(q):
        groups, text = lists[q["chapter"]]
        async with sem:
            t0 = time.time()
            r = await client.chat.completions.create(
                model=MODEL, temperature=0, max_tokens=40, extra_body=NO_THINK,
                messages=[{"role": "user", "content": text + ask_text(q["question"])}])
        latency = time.time() - t0
        fallback = gs.search(q["question"], q["chapter"], len(groups), "top2")
        rank = parse_rank(r.choices[0].message.content, q["chapter"], gs, fallback)
        det = getattr(r.usage, "prompt_tokens_details", None)
        return {"qid": q["qid"], "chapter": q["chapter"], "reply": r.choices[0].message.content,
                "named_groups": len(parse_rank(r.choices[0].message.content, q["chapter"], gs, [])),
                "ranked_groups": [list(g) for g in rank],
                "latency_s": round(latency, 3), "prompt_tokens": r.usage.prompt_tokens,
                "cached_tokens": (det.cached_tokens if det else None) or 0}

    rows = await asyncio.gather(*[one(q) for q in qs])
    with open(args.out, "w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    ev = {q["qid"]: set(q["evidence"]) for q in qs}
    print(f"model search over {len(rows)} questions, avg prompt {sum(r['prompt_tokens'] for r in rows) / len(rows):.0f} "
          f"tokens, mean latency {sum(r['latency_s'] for r in rows) / len(rows):.2f}s, cached {100 * sum(r['cached_tokens'] for r in rows) / sum(r['prompt_tokens'] for r in rows):.0f}%")
    for g in (1, 2, 3):
        ok = pg = 0
        for r in rows:
            pages = set(gs.pages_for([tuple(x) for x in r["ranked_groups"][:g]]))
            ok += ev[r["qid"]] <= pages
            pg += len(pages)
        print(f"  {g} group(s): all evidence {ok}/{len(rows)} ({pg / len(rows):.1f} pages)")


if __name__ == "__main__":
    asyncio.run(main())
