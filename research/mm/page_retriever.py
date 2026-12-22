"""Find the manga pages that best match a question (BM25 over page captions).

BM25 is the classic search-engine scoring: a page scores high when it contains
the question's words, especially rare words (a character name beats "the").
Pure Python, no downloads.

    r = PageRetriever.from_jsonl("reverse_captions.jsonl", use_labels=True)
    r.search("Who takes the badge?", k=4, chapter="004")
    -> [("004_0007", 7.31), ("004_0003", 6.02), ...]
"""
import json, math, re
from collections import Counter

_STOP = set("a an the and or of to in on at is are was were be been it its this that with "
            "for as by from he she they his her their him them what who when where why how "
            "does do did page manga re zero starting life another world".split())


def _tokens(text):
    return [w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP]


class PageRetriever:
    def __init__(self, pages, k1=1.5, b=0.75):
        """pages: list of dicts with 'page', 'chapter', 'text'."""
        self.pages = pages
        self.k1, self.b = k1, b
        self.tf = [Counter(_tokens(p["text"])) for p in pages]
        self.len = [sum(t.values()) for t in self.tf]
        self.avg = sum(self.len) / max(1, len(self.len))
        df = Counter(w for t in self.tf for w in t)
        n = len(pages)
        self.idf = {w: math.log(1 + (n - d + 0.5) / (d + 0.5)) for w, d in df.items()}

    @classmethod
    def from_jsonl(cls, path, use_labels=True):
        """use_labels=True adds the dataset's character names to each page's text."""
        pages = []
        for line in open(path):
            r = json.loads(line)
            text = r["caption"] + (" " + " ".join(r["labels"]) if use_labels else "")
            pages.append({"page": r["page"], "chapter": r["chapter"], "text": text})
        pages.sort(key=lambda p: p["page"])
        return cls(pages)

    def score(self, query, i):
        tf, s = self.tf[i], 0.0
        norm = self.k1 * (1 - self.b + self.b * self.len[i] / self.avg)
        for w in set(_tokens(query)):
            if w in tf:
                s += self.idf[w] * tf[w] * (self.k1 + 1) / (tf[w] + norm)
        return s

    def search(self, query, k=4, chapter=None):
        """Top-k (page_id, score), best first. chapter limits the search to one chapter."""
        hits = [(p["page"], self.score(query, i)) for i, p in enumerate(self.pages)
                if chapter is None or p["chapter"] == chapter]
        hits.sort(key=lambda h: (-h[1], h[0]))
        return hits[:k]
