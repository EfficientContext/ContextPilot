"""Group search: score whole fixed page groups instead of single pages.

Page groups (page-groups-2026-12-08.md) send every fixed group of 6 pages that
holds a search hit. The hits still come from scoring single pages, and one
page's caption often misses what the question asks about. Here the search
scores the groups themselves, in four ways:

  page   today: score pages, take their groups in rank order (baseline)
  bm25   BM25 over each group's captions joined into one text
  sum    group score = sum of its pages' BM25 scores
  top2   group score = sum of its two best pages' BM25 scores (a scene often
         spans two pages)

Every method returns the G best groups (G = 1, 2, 3), so all send about the
same number of pages; the free check compares how often all evidence pages
are inside. "need" is the fewest groups that could hold all the evidence.

    python group_search.py --data <dir with reverse_captions.jsonl>   # recall table, no GPU
"""
import argparse, json, os, sys
from collections import defaultdict

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from page_retriever import PageRetriever  # noqa: E402

METHODS = ("page", "bm25", "sum", "top2")
SIZE = 6


class GroupSearch:
    def __init__(self, captions_path, size=SIZE):
        caps = [json.loads(l) for l in open(captions_path)]
        self.by_ch = defaultdict(list)
        for c in sorted(caps, key=lambda c: c["page"]):
            self.by_ch[c["chapter"]].append(c["page"])
        self.size = size
        self.group_of = {p: (ch, i // size) for ch, ps in self.by_ch.items() for i, p in enumerate(ps)}
        self.pages_of = defaultdict(list)
        for p, g in self.group_of.items():
            self.pages_of[g].append(p)
        for g in self.pages_of:
            self.pages_of[g].sort()
        self.pages = PageRetriever.from_jsonl(captions_path, use_labels=True)
        text = {p["page"]: p["text"] for p in self.pages.pages}
        self.groups = PageRetriever([{"page": g, "chapter": g[0], "text": " ".join(text[p] for p in ps)}
                                     for g, ps in self.pages_of.items()])

    def search(self, question, chapter, n_groups, method):
        """-> list of group ids, best first."""
        if method == "bm25":
            return [g for g, _ in self.groups.search(question, k=n_groups, chapter=chapter)]
        hits = self.pages.search(question, k=len(self.by_ch[chapter]), chapter=chapter)
        if method == "page":
            out = []
            for p, _ in hits:
                if self.group_of[p] not in out:
                    out.append(self.group_of[p])
            return out[:n_groups]
        per = defaultdict(list)
        for p, s in hits:
            per[self.group_of[p]].append(s)
        k = None if method == "sum" else 2
        score = {g: sum(sorted(s, reverse=True)[:k]) for g, s in per.items()}
        return sorted(score, key=lambda g: (-score[g], g))[:n_groups]

    def pages_for(self, groups):
        return sorted(p for g in groups for p in self.pages_of[g])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="/root/mm/data")
    args = ap.parse_args()
    gs = GroupSearch(f"{args.data}/reverse_captions.jsonl")
    qs = [q for q in map(json.loads, open(f"{args.data}/reverse_questions_checked.jsonl")) if q["multi_page"]]
    need = [len({gs.group_of[p] for p in q["evidence"]}) for q in qs]
    print(f"{len(qs)} questions; evidence spans 1 group: {need.count(1)}, 2: {need.count(2)}, "
          f"3+: {sum(n > 2 for n in need)}")
    print(f"{'method':<7}" + "".join(f"{'G=' + str(g) + ' all ev (pages)':>22}" for g in (1, 2, 3)))
    for m in METHODS:
        cells = []
        for g in (1, 2, 3):
            ok = pg = 0
            for q in qs:
                pages = set(gs.pages_for(gs.search(q["question"], q["chapter"], g, m)))
                ok += set(q["evidence"]) <= pages
                pg += len(pages)
            cells.append(f"{ok:>12}/{len(qs)} ({pg / len(qs):4.1f})")
        print(f"{m:<7}" + "".join(f"{c:>22}" for c in cells))
    print(f"{'best':<7}" + "".join(f"{sum(n <= g for n in need):>12}/{len(qs)}       " for g in (1, 2, 3)))


if __name__ == "__main__":
    main()
