"""Real GPU runs for block sizes (block-size-2026-12-22.md).

Model search, best 2 blocks, mixed-chapter stream, one request at a time,
page order "extend". Each size runs at three starts spread over the block
(first block that many pages long; 0 = a full first block), fixed before any
answer was seen. Sizes are interleaved so no size always runs on a warmer
image cache.

    /root/vllm/bin/python block_runs.py            # all runs, about 30 minutes
    python3 block_runs.py --summary --data <dir>   # table from the saved files
"""
import argparse, asyncio, json, os, statistics as st, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from block_search import Data, choose, fixed  # noqa: E402

RUNS = [(6, 0), (8, 0), (10, 0), (10, 3), (8, 3), (6, 2), (8, 5), (10, 7), (6, 4)]


def summary(data, label=""):
    print(f"{'size start':<12}{'pages':>6}{'found':>7}{'cached':>8}{'TTFT':>7}{'right':>7}{'right if found':>16}")
    per = defaultdict(list)
    for size, shift in sorted(RUNS):
        path = f"{data}/blockrun_{size}_{shift}{label}.jsonl"
        if label and not os.path.exists(path):
            continue
        rows = [json.loads(l) for l in open(path)] if os.path.exists(path) else []
        if len(rows) != 59:
            print(f"{size:<4}{shift:<8} incomplete ({len(rows)} rows)")
            continue
        ev = [r for r in rows if r["all_ev"]]
        v = (sum(len(r["pages"]) for r in rows) / 59, len(ev),
             100 * sum(r["cached_tokens"] for r in rows) / sum(r["prompt_tokens"] for r in rows),
             sum(r["ttft_s"] for r in rows) / 59, sum(r["score"] == 2 for r in rows),
             100 * sum(r["score"] == 2 for r in ev) / len(ev))
        per[size].append(v)
        print(f"{size:<4}{shift:<8}{v[0]:>6.1f}{v[1]:>7}{v[2]:>7.0f}%{v[3]:>7.2f}{v[4]:>7}{v[5]:>15.0f}%")
    for size, vs in per.items():
        v = [st.mean(x) for x in zip(*vs)]
        print(f"{size:<4}{'mean':<8}{v[0]:>6.1f}{v[1]:>7.1f}{v[2]:>7.0f}%{v[3]:>7.2f}{v[4]:>7.1f}{v[5]:>15.0f}%  ({len(vs)} starts)")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/root/mm/data")
    ap.add_argument("--summary", action="store_true")
    ap.add_argument("--order", choices=("extend", "shared"), default="extend")
    ap.add_argument("--size", type=int, default=None, help="only this block size")
    ap.add_argument("--label", default="", help="added to the file names, e.g. _snap for another server setup")
    ap.add_argument("--limit", type=int, default=None, help="only the first N questions (smoke test)")
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    args = ap.parse_args()
    if args.summary:
        return summary(args.data, args.label)
    from stress_groups import run
    D = Data(args.data)
    files = {c["page"]: c["file"] for c in map(json.loads, open(f"{args.data}/reverse_captions.jsonl"))}
    args.concurrency = 1
    for size, shift in [r for r in RUNS if args.size in (None, r[0])][:1 if args.limit else None]:
        args.pick = f"b{size}s{shift}"
        args.out = f"{args.data}/blockrun_{'smoke' if args.limit else f'{size}_{shift}{args.label}'}.jsonl"
        if os.path.exists(args.out):
            print(f"{args.out} exists, skipped", flush=True)
            continue
        _, prompts = choose(D, {ch: fixed(len(ps), size, shift) for ch, ps in D.by_ch.items()}, "model", 2, args.order)
        asyncio.run(run(prompts[:args.limit], files, args))


if __name__ == "__main__":
    main()
