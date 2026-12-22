"""Which block size is best, and do scene blocks beat fixed ones? (free check)

Page groups (page-groups-2026-12-08.md) cut a chapter into blocks of 6 pages.
Only 4 and 6 were ever tried. Here any way of cutting a chapter is scored
without a GPU:

  one block   questions whose evidence pages all sit in a single block
  found       questions whose evidence is all inside the blocks we would send
  pages       pages sent per question
  reuse       share of pages at the start of the prompt that repeat an earlier
              prompt's whole page list (unlimited cache), mixed-chapter stream

Two searches: "words" (top 2 BM25 page hits, their blocks) and "model" (the
pages named by model_search.py, blocks in order of first mention, best N).

Careful: the questions were written from windows of 8 pages that start every 4
pages, so blocks of 4 or 8 line up with the windows by construction. Every
size is therefore also scored at every shift (first block shorter) and
averaged; the average is the fair number, and the spread shows how much is
luck.

Scene blocks: scene_breaks.json (scene_breaks.py) lists the pages where a new
scene starts. Scenes longer than --max are cut into equal parts, scenes shorter
than --min join the shorter neighbour. Control: the same block lengths in a
random order, so only WHERE the cuts fall differs.

    python block_search.py --data <dir>
"""
import argparse, itertools, json, os, random, statistics as st, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import re  # noqa: E402
from page_retriever import PageRetriever  # noqa: E402
from stress_groups import extend_order, simulate  # noqa: E402


def fixed(n, size, shift=0):
    """Block lengths for n pages; shift > 0 makes the first block that short."""
    out = [shift] if shift else []
    while sum(out) < n:
        out.append(min(size, n - sum(out)))
    return out


def scenes(n, starts, lo, hi):
    """Scene start positions -> block lengths between lo and hi where possible."""
    cuts = sorted({0, *[s for s in starts if 0 < s < n]}) + [n]
    lens = [b - a for a, b in zip(cuts, cuts[1:])]
    while len(lens) > 1 and min(lens) < lo:
        i = lens.index(min(lens))
        nb = [j for j in (i - 1, i + 1) if 0 <= j < len(lens)]
        j = min(nb, key=lambda j: lens[j])
        a, b = min(i, j), max(i, j)
        lens[a:b + 1] = [lens[a] + lens[b]]
    out = []
    for l in lens:
        k = -(-l // hi)
        out += [l // k + (r < l % k) for r in range(k)]
    return out


class Data:
    def __init__(self, d, seed=0):
        path = f"{d}/reverse_captions.jsonl"
        self.by_ch = defaultdict(list)
        for c in sorted(map(json.loads, open(path)), key=lambda c: c["page"]):
            self.by_ch[c["chapter"]].append(c["page"])
        self.qs = [q for q in map(json.loads, open(f"{d}/reverse_questions_checked.jsonl")) if q["multi_page"]]
        self.qs.sort(key=lambda q: q["qid"])
        random.Random(seed).shuffle(self.qs)
        ret = PageRetriever.from_jsonl(path, use_labels=True)
        self.hits = {q["qid"]: ret.search(q["question"], k=len(self.by_ch[q["chapter"]]), chapter=q["chapter"])
                     for q in self.qs}
        self.named = {}
        for r in map(json.loads, open(f"{d}/model_search.jsonl")):
            pages = [f"{r['chapter']}_{int(m):04d}" for m in re.findall(r"\d+", r["reply"] or "")]
            self.named[r["qid"]] = [p for p in dict.fromkeys(pages) if p in self.by_ch[r["chapter"]]]


def shared_first(blocks, members, earlier):
    """Order the blocks so the prompt shares its longest start with any earlier
    prompt (ties: reading order). Pays off when the server can resume after a
    shared first block, not only after a whole earlier prompt."""
    def common(a, b):
        return next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))
    orders = [[p for b in perm for p in members[b]] for perm in itertools.permutations(sorted(blocks))]
    return max(orders, key=lambda o: max((common(o, e) for e in earlier), default=0))


def choose(D, lens_of, search, n, order="extend"):
    """lens_of: chapter -> block lengths. order: extend (start with a whole
    earlier prompt if one fits) or shared (shared_first).
    -> (questions with all evidence in one block, [(question, ordered pages)])"""
    block, members = {}, defaultdict(list)
    for ch, lens in lens_of.items():
        assert sum(lens) == len(D.by_ch[ch]), (ch, lens)
        ids = [b for b, l in enumerate(lens) for _ in range(l)]
        for p, b in zip(D.by_ch[ch], ids):
            block[p] = (ch, b)
            members[(ch, b)].append(p)
    one = 0
    earlier, prompts = [], []
    for q in D.qs:
        ev = set(q["evidence"])
        one += len({block[p] for p in ev}) == 1
        if search == "words":
            picked = {block[p] for p, _ in D.hits[q["qid"]][:n]}
        else:
            # named blocks first, then BM25 (sum of the two best pages), as model_search.py
            ranked = list(dict.fromkeys(block[p] for p in D.named[q["qid"]]))
            per = defaultdict(list)
            for p, s in D.hits[q["qid"]]:
                per[block[p]].append(s)
            ranked += sorted((b for b in per if b not in ranked),
                            key=lambda b: (-sum(sorted(per[b], reverse=True)[:2]), b))
            picked = set(ranked[:n])
        pages = {p for b in picked for p in members[b]}
        lst = shared_first(picked, members, earlier) if order == "shared" else extend_order(pages, earlier)
        earlier.append(lst)
        prompts.append((q, lst))
    return one, prompts


def score(D, lens_of, search, n):
    """-> (one block, found, pages/q, reuse %)"""
    one, prompts = choose(D, lens_of, search, n)
    found = sum(set(q["evidence"]) <= set(p) for q, p in prompts)
    sent, free, _ = simulate(prompts, 10 ** 12)
    return one, found, sent / len(D.qs), 100 * free / sent


SEARCHES = (("words", 2), ("model", 1), ("model", 2))


def row(name, D, lens_list):
    """Average over several cuttings (shifts or shuffles); found also as min-max."""
    cells = [f"{name:<24}{st.mean(score(D, l, 'words', 2)[0] for l in lens_list):>6.1f}"]
    for s, n in SEARCHES:
        r = [score(D, l, s, n) for l in lens_list]
        f = [x[1] for x in r]
        cells.append(f"{st.mean(f):>6.1f} ({min(f)}-{max(f)}) {st.mean(x[2] for x in r):>5.1f}p {st.mean(x[3] for x in r):>3.0f}%")
    print(" | ".join(cells), flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/root/mm/data")
    ap.add_argument("--breaks", default=None, help="scene_breaks.json")
    ap.add_argument("--shuffles", type=int, default=30)
    ap.add_argument("--only", default="all", help="fixed, or one variant name in --breaks (to run parts in parallel)")
    args = ap.parse_args()
    D = Data(args.data)
    n_of = {ch: len(ps) for ch, ps in D.by_ch.items()}
    print(f"{len(D.qs)} questions. Columns: found (min-max), pages/q, reuse")
    print(f"{'cut':<24}{'1 blk':>6} | " + " | ".join(f"{s + ' ' + str(n):^24}" for s, n in SEARCHES))
    for size in (3, 4, 5, 6, 7, 8, 9, 10, 12) if args.only in ("all", "fixed") else ():
        row(f"fixed {size}, shift 0", D, [{ch: fixed(n, size) for ch, n in n_of.items()}])
        row(f"fixed {size}, all shifts", D, [{ch: fixed(n, size, s) for ch, n in n_of.items()} for s in range(size)])
    if not args.breaks:
        return
    for label, breaks in json.load(open(args.breaks)).items():
        if args.only not in ("all", label):
            continue
        starts = {ch: [D.by_ch[ch].index(p) for p in ps] for ch, ps in breaks.items()}
        for lo, hi in ((1, 99), (2, 8), (3, 8), (4, 8), (4, 10), (5, 10)):
            lens = {ch: scenes(n, starts[ch], lo, hi) for ch, n in n_of.items()}
            mean = st.mean(l for v in lens.values() for l in v)
            row(f"{label} {lo}-{hi} (~{mean:.1f})", D, [lens])
            rnd = []
            for s in range(args.shuffles):
                rng = random.Random(s)
                rnd.append({ch: rng.sample(v, len(v)) for ch, v in lens.items()})
            row("  same lengths, shuffled", D, rnd)


if __name__ == "__main__":
    main()
