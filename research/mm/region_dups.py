"""How much of a manga page is repeated at the level of image tokens?

Qwen3.8 cuts an image into 16x16 pixel patches and merges each 2x2 group into
one token, so one token = one 32x32 pixel square of the resized page. This
script cuts every Re:Verse page into those squares (no GPU, pixels only) and
counts, per chapter:

  blank      the square is plain white or plain black (margins, gutters,
             empty speech-bubble space)
  dup_page   a near-copy of another square earlier on the same page
  dup_prev   a near-copy of a square on an earlier page of the chapter
             (and not already counted above)

"Near-copy": both squares shrunk to 8x8 and rounded to 16 grey levels give the
same fingerprint. The squares are also split by where they sit, using the
dataset's boxes: character, text box, or neither (background).

Caveat: two equal squares do not give equal model memory, because the vision
encoder and the language model mix in context. This is a ceiling on what
token merging or region-level dedup could target, not a measured saving.

    /root/vllm/bin/python region_dups.py
"""
import argparse, glob, json, os
from collections import Counter, defaultdict

import numpy as np
from PIL import Image

DATA = "/root/mm/data/reverse/data"
TILE = 32
TEXT_CLASSES = {12, 13, 14}  # dbox, sbox, tbox (see data.yaml)


def model_size(w, h):
    """Round each side to a multiple of 32, like Qwen's resize (close enough)."""
    return max(TILE, round(w / TILE) * TILE), max(TILE, round(h / TILE) * TILE)


def tiles(path):
    img = Image.open(path).convert("L")
    img = img.resize(model_size(*img.size), Image.BICUBIC)
    a = np.asarray(img, dtype=np.float32)
    gh, gw = a.shape[0] // TILE, a.shape[1] // TILE
    t = a.reshape(gh, TILE, gw, TILE).transpose(0, 2, 1, 3)  # gh, gw, 32, 32
    return t, gh, gw


def fingerprint(tile):
    small = tile.reshape(8, 4, 8, 4).mean(axis=(1, 3))
    return (small // 16).astype(np.uint8).tobytes()


def region_map(label_path, gh, gw):
    """Per tile: 'char', 'text' or 'bg', from the YOLO boxes (text wins over char)."""
    kind = np.full((gh, gw), "bg", dtype=object)
    boxes = []
    for line in open(label_path):
        f = line.split()
        if len(f) >= 5:
            c, cx, cy, w, h = int(f[0]), *map(float, f[1:5])
            boxes.append((c in TEXT_CLASSES, cx, cy, w, h))
    for is_text in (False, True):
        for t, cx, cy, w, h in boxes:
            if t != is_text:
                continue
            x0, x1 = int((cx - w / 2) * gw), int(np.ceil((cx + w / 2) * gw))
            y0, y1 = int((cy - h / 2) * gh), int(np.ceil((cy + h / 2) * gh))
            kind[max(0, y0):y1, max(0, x0):x1] = "text" if t else "char"
    return kind


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/mm/data/region_dups.json")
    args = ap.parse_args()
    imgs = sorted(glob.glob(f"{DATA}/images/*.jpg"))
    by_ch = defaultdict(list)
    for p in imgs:
        by_ch[os.path.basename(p)[:3]].append(p)

    total = Counter()
    by_kind = defaultdict(Counter)
    per_ch = {}
    for ch, pages in sorted(by_ch.items()):
        seen = set()
        c = Counter()
        for p in pages:
            t, gh, gw = tiles(p)
            kind = region_map(f"{DATA}/labels/{os.path.basename(p)[:-4]}.txt", gh, gw)
            page_seen = set()
            for y in range(gh):
                for x in range(gw):
                    tile, k = t[y, x], kind[y, x]
                    m, s = tile.mean(), tile.std()
                    if s < 4 and (m > 240 or m < 15):
                        cat = "blank"
                    else:
                        fp = fingerprint(tile)
                        if fp in page_seen:
                            cat = "dup_page"
                        elif fp in seen:
                            cat = "dup_prev"
                        else:
                            cat = "unique"
                        page_seen.add(fp)
                    c[cat] += 1
                    c["tokens"] += 1
                    by_kind[k][cat] += 1
                    by_kind[k]["tokens"] += 1
            seen |= page_seen
        per_ch[ch] = dict(c)
        total.update(c)
        print(ch, {k: f"{100 * v / c['tokens']:.1f}%" for k, v in c.items() if k != "tokens"},
              f"tokens {c['tokens']}", flush=True)

    def pct(c):
        return {k: round(100 * v / c["tokens"], 1) for k, v in c.items() if k != "tokens"} | {"tokens": c["tokens"]}

    res = {"all": pct(total), "by_region": {k: pct(v) for k, v in by_kind.items()}, "per_chapter": per_ch}
    json.dump(res, open(args.out, "w"), indent=1)
    print("\nall:", res["all"])
    for k, v in res["by_region"].items():
        print(f"{k}:", v)


if __name__ == "__main__":
    main()
