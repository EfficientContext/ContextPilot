"""How much image work does RAG repeat, and how much does the cache save?

Setup: a "session" is a list of questions about one chapter, asked one after
another. For each question we fetch the top-k pages and send them to the model
with the question. Pages fetched by an earlier question in the same session
were already processed once; ideally that work is reused.

Three ways to order the fetched pages in the prompt:
  score       best match first (what a plain RAG system does)
  chrono      page-number order (reading order)
  seen_first  pages already sent earlier in this session first, in the order
              they were first sent, then new pages (ContextPilot-style: keep a
              stable start so more of the prompt matches an earlier one)
  extend      ContextPilot-style "grow an earlier prompt": find the longest
              earlier prompt of the session whose pages are all in this
              fetch, copy its exact page order, then add the new pages in
              reading order (reading order if none fits)
  chapter     no search: every page of the chapter in reading order (the
              "one long prompt" setup; not in the default list)

Which pages to fetch (added 2026-12-08):
  --nb W      each hit plus every page within W pages of it (same chapter)
  --block B   cut each chapter into fixed groups of B pages in a row and fetch
              every group that holds a hit, so two questions about the same
              scene fetch exactly the same pages

Two ways to count savings:
  --mode simulate  (no GPU) page-level prefix match against every earlier
                   prompt of the session, plus the "ideal" figure: every page
                   seen before counts as reusable, wherever it sits, plus a
                   "strict" figure: only an earlier prompt's whole page list
                   at the start counts (closest to what the hybrid model's
                   cache actually reuses).
  --mode real      send the prompts to vLLM and read cached_tokens
                   (server needs --enable-prompt-tokens-details). Each
                   session+order run gets its own tag at the start of the
                   prompt so runs never share cache with each other.

    python rag_reuse.py --captions reverse_captions.jsonl --sessions sessions.json --mode simulate
    python rag_reuse.py ... --mode real --out real.jsonl

Real questions: --questions reverse_questions_checked.jsonl builds one session
per chapter from the multi-page questions. Then real mode asks for a short
answer, a judge call grades it against the reference, and the summary adds
answer accuracy and evidence recall (share of the pages that hold the answer
that the search found).
"""
import argparse, base64, json, os, random, time, uuid
from collections import defaultdict

from page_retriever import PageRetriever
from check_questions import answer_text, judge_text, is_yes, NO_THINK

ORDERS = ("score", "chrono", "seen_first", "extend")
PAGE_TOKENS = 1150  # measured on Re:Verse pages (900x1300)


def fetch(hits, ch_pages, nb=0, block=0):
    """Widen [(page, score)] hits (best first) with neighbours or whole blocks.
    Returns [(page, rank)]: added pages get the rank of the hit that pulled them in."""
    if not (nb or block):
        return hits
    pos = {p: i for i, p in enumerate(ch_pages)}
    out = {}
    for rank, (h, _) in enumerate(hits):
        i = pos[h]
        lo, hi = ((i // block) * block, (i // block + 1) * block) if block else (i - nb, i + nb + 1)
        for p in [h] + ch_pages[max(0, lo):hi]:
            out.setdefault(p, -rank)
    return sorted(out.items(), key=lambda x: (-x[1], x[0]))


def order_pages(hits, order, seen, earlier=()):
    """hits: [(page, score)] best first. seen: pages already sent, in first-sent order.
    earlier: page lists of earlier prompts in this session (for "extend")."""
    pages = [p for p, _ in hits]
    if order == "score":
        return pages
    if order == "chrono":
        return sorted(pages)
    if order == "extend":
        fits = [e for e in earlier if set(e) <= set(pages)]
        base = max(fits, key=len) if fits else []
        return list(base) + sorted(p for p in pages if p not in base)
    old = [p for p in seen if p in pages]
    return old + [p for p in pages if p not in old]


def query_text(q):
    """Placeholder questions are strings; real ones are dicts with options."""
    return q if isinstance(q, str) else q["question"]


def build_session_prompts(retriever, session, k, order, nb=0, block=0):
    """-> list of (question, [pages in prompt order])."""
    seen, out = [], []
    ch_pages = [p["page"] for p in retriever.pages if p["chapter"] == session.get("chapter")]
    if order == "chapter":
        return [(q, ch_pages) for q in session["questions"]]
    for q in session["questions"]:
        hits = retriever.search(query_text(q), k=k, chapter=session.get("chapter"))
        hits = fetch(hits, ch_pages, nb, block)
        pages = order_pages(hits, order, seen, [p for _, p in out])
        out.append((q, pages))
        seen += [p for p in pages if p not in seen]
    return out


def simulate(prompts):
    """Page-level counts for one session. Prefix reuse = longest run of leading
    pages identical to the start of any earlier prompt."""
    earlier, seen = [], set()
    sent = prefix = ideal = strict = 0
    for _, pages in prompts:
        best = 0
        for e in earlier:
            n = 0
            while n < min(len(e), len(pages)) and e[n] == pages[n]:
                n += 1
            best = max(best, n)
        sent += len(pages)
        prefix += best
        ideal += sum(p in seen for p in pages)
        strict += max([len(e) for e in earlier if pages[:len(e)] == e] or [0])
        earlier.append(pages)
        seen.update(pages)
    return {"pages_sent": sent, "prefix_reused": prefix, "seen_before": ideal, "strict_reused": strict}


def run_real(prompts, files, client, model, tag):
    rows = []
    for q, pages in prompts:
        content = [{"type": "text", "text": f"[run {tag}] Pages from the manga Re:Zero follow."}]
        for p in pages:
            b64 = base64.b64encode(open(files[p], "rb").read()).decode()
            content.append({"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}})
        mcq = not isinstance(q, str)
        content.append({"type": "text", "text": answer_text(q) if mcq else f"Question: {q}\nAnswer briefly."})
        t = time.time()
        r = client.chat.completions.create(
            model=model, temperature=0, max_tokens=1,
            messages=[{"role": "user", "content": content}],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
        det = getattr(r.usage, "prompt_tokens_details", None)
        rows.append({"pages": pages, "prompt_tokens": r.usage.prompt_tokens,
                     "cached_tokens": (det.cached_tokens if det else None) or 0,
                     "latency_s": round(time.time() - t, 3)})
        if mcq:
            # Timing above used a 1-token reply. Now get the real answer: the
            # prompt is identical, so vLLM serves it from cache.
            a = client.chat.completions.create(
                model=model, temperature=0, max_tokens=120, extra_body=NO_THINK,
                messages=[{"role": "user", "content": content}])
            resp = (a.choices[0].message.content or "").strip()
            j = client.chat.completions.create(
                model=model, temperature=0, max_tokens=3, extra_body=NO_THINK,
                messages=[{"role": "user", "content": judge_text(q, resp)}])
            rows[-1].update(qid=q["qid"], response=resp, correct=is_yes(j.choices[0].message.content),
                            evidence_found=sum(p in pages for p in q["evidence"]),
                            evidence_total=len(q["evidence"]))
    return rows


def sessions_from_questions(path, per_session, seed=0):
    """One session per chapter from checked questions (multi_page only), in a
    fixed random order; long chapters are split into sessions of per_session."""
    by_ch = {}
    for line in open(path):
        q = json.loads(line)
        if q.get("multi_page"):
            by_ch.setdefault(q["chapter"], []).append(q)
    rng, sessions = random.Random(seed), []
    for ch in sorted(by_ch):
        qs = sorted(by_ch[ch], key=lambda q: q["qid"])
        rng.shuffle(qs)
        for i in range(0, len(qs), per_session):
            sessions.append({"chapter": ch, "questions": qs[i:i + per_session]})
    return sessions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--captions", required=True)
    ap.add_argument("--sessions", help="JSON list of {chapter, questions}")
    ap.add_argument("--questions", help="checked questions jsonl (use instead of --sessions)")
    ap.add_argument("--per-session", type=int, default=10)
    ap.add_argument("--k", type=int, default=4)
    ap.add_argument("--nb", type=int, default=0, help="also fetch W pages each side of a hit")
    ap.add_argument("--block", type=int, default=0, help="fetch fixed groups of B pages")
    ap.add_argument("--mode", choices=("simulate", "real"), default="simulate")
    ap.add_argument("--orders", default=",".join(ORDERS))
    ap.add_argument("--no-labels", action="store_true", help="search captions only")
    ap.add_argument("--out", help="real mode: write per-request rows here")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    ap.add_argument("--model", default="Qwen/Qwen3.8-27B-FP8")
    args = ap.parse_args()

    retriever = PageRetriever.from_jsonl(args.captions, use_labels=not args.no_labels)
    files = {json.loads(l)["page"]: json.loads(l)["file"] for l in open(args.captions)}
    sessions = (sessions_from_questions(args.questions, args.per_session) if args.questions
                else json.load(open(args.sessions)))
    orders = args.orders.split(",")
    tot = defaultdict(lambda: defaultdict(float))

    client = None
    if args.mode == "real":
        from openai import OpenAI
        client = OpenAI(base_url=args.base_url, api_key="EMPTY")
        out = open(args.out, "a") if args.out else None

    for si, s in enumerate(sessions):
        for order in orders:
            prompts = build_session_prompts(retriever, s, args.k, order, args.nb, args.block)
            sim = simulate(prompts)
            for key, v in sim.items():
                tot[order][key] += v
            if args.mode == "real":
                tag = uuid.uuid4().hex[:8]
                rows = run_real(prompts, files, client, args.model, tag)
                for i, r in enumerate(rows):
                    tot[order]["prompt_tokens"] += r["prompt_tokens"]
                    tot[order]["cached_tokens"] += r["cached_tokens"]
                    tot[order]["latency_s"] += r["latency_s"]
                    if "correct" in r:
                        tot[order]["mcq"] += 1
                        tot[order]["correct"] += r["correct"]
                        tot[order]["ev_found"] += r["evidence_found"]
                        tot[order]["ev_total"] += r["evidence_total"]
                    if out:
                        out.write(json.dumps({"session": si, "chapter": s.get("chapter"), "order": order,
                                              "k": args.k, "nb": args.nb, "block": args.block,
                                              "turn": i, **r}) + "\n")
                if out:
                    out.flush()
        print(f"session {si + 1}/{len(sessions)} done", flush=True)

    print(f"\n{len(sessions)} sessions, k={args.k}, nb={args.nb}, block={args.block}, "
          f"{sum(len(s['questions']) for s in sessions)} questions per order")
    for order in orders:
        t = tot[order]
        line = (f"{order:>10}: pages sent {int(t['pages_sent'])}, "
                f"seen before {100 * t['seen_before'] / t['pages_sent']:.0f}% (ideal reuse), "
                f"prefix-reusable {100 * t['prefix_reused'] / t['pages_sent']:.0f}%, "
                f"strict {100 * t['strict_reused'] / t['pages_sent']:.0f}% (simulated)")
        if args.mode == "real":
            line += (f", vLLM cached {100 * t['cached_tokens'] / t['prompt_tokens']:.0f}% of "
                     f"{int(t['prompt_tokens'])} tokens, total prefill {t['latency_s']:.1f}s")
            if t["mcq"]:
                line += (f", accuracy {100 * t['correct'] / t['mcq']:.1f}% of {int(t['mcq'])}, "
                         f"evidence recall {100 * t['ev_found'] / t['ev_total']:.0f}%")
        print(line)


if __name__ == "__main__":
    main()
