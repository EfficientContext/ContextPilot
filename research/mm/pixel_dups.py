"""Pixel-level duplication in Re:Verse, at several sizes and strictness levels.

region_dups.py only counted exact fingerprint matches of 32 x 32 squares. This
one asks a looser question: for every square, how close is the most similar
square somewhere else? It checks three square sizes:
  32 px   one image token (Qwen3.8: 16 px patches, merged 2 x 2)
  64 px   2 x 2 tokens
  128 px  4 x 4 tokens (about the size of a face or a speech bubble)
and three places to look for the match:
  page    another square on the same page
  chapter a square on an earlier page of the same chapter
  book    a square on any other page of the whole book

Similarity: each square is shrunk to 8 x 8 grey pixels, and we take the RMS
difference (0 = identical, 255 = opposite). Thresholds reported: <= 4 (looks
identical), <= 8 (near copy), <= 16 (clearly similar). Blank squares (plain
white or black) and flat squares (one even grey, no detail) are counted
separately and left out of the matching, since they match trivially.

Full-resolution check: the 8 x 8 shrink hides fine detail (a black square with
lettering can "match" a plain black one), so every best match is re-measured
at full square resolution, and the verified matches are sorted by content:
ink (mostly black), paper (mostly white) or mixed.

Grid caveat: squares are cut on a fixed grid, so the same drawing shifted by a
few pixels may not match. These numbers are a lower bound for "same content".

Also saves example pairs (the closest cross-page matches with real detail) as
PNG sheets in --figs. These show licensed pages: keep them on the box or in a
private scratch folder, never in the repo.

    /root/vllm/bin/python pixel_dups.py
"""
import argparse, glob, json, os
from collections import defaultdict

import numpy as np
import torch
from PIL import Image, ImageDraw

DATA = "/root/mm/data/reverse/data"
THRESH = (4, 8, 16)


def load(path):
    img = Image.open(path).convert("L")
    w, h = img.size
    img = img.resize((max(32, round(w / 32) * 32), max(32, round(h / 32) * 32)), Image.BICUBIC)
    return np.asarray(img, dtype=np.float32)


def cut(a, size):
    gh, gw = a.shape[0] // size, a.shape[1] // size
    t = a[:gh * size, :gw * size].reshape(gh, size, gw, size).transpose(0, 2, 1, 3)
    return t.reshape(gh * gw, size, size), gh, gw


def shrink(t, size):
    f = size // 8
    return t.reshape(len(t), 8, f, 8, f).mean(axis=(2, 4)).reshape(len(t), 64)


def nearest(x, groups, scope, dev, chunk=2048):
    """For each row of x, RMS distance to the closest row allowed by scope.
    groups: (page index, chapter index) per row."""
    xt = torch.tensor(x, device=dev)
    page = torch.tensor(groups[:, 0], device=dev)
    chap = torch.tensor(groups[:, 1], device=dev)
    sq = (xt * xt).sum(1)
    best = torch.empty(len(x), device=dev)
    arg = torch.empty(len(x), dtype=torch.long, device=dev)
    idx = torch.arange(len(x), device=dev)
    for s in range(0, len(x), chunk):
        e = min(s + chunk, len(x))
        d = (sq[s:e, None] + sq[None, :] - 2 * xt[s:e] @ xt.T).clamp_min(0) / 64
        p, c = page[s:e, None], chap[s:e, None]
        if scope == "page":
            ok = (page[None, :] == p) & (idx[None, :] != idx[s:e, None])
        elif scope == "chapter":
            ok = (chap[None, :] == c) & (page[None, :] < p)
        else:
            ok = page[None, :] != p
        d = d.masked_fill(~ok, float("inf"))
        v, i = d.min(1)
        best[s:e], arg[s:e] = v.sqrt(), i
    return best.cpu().numpy(), arg.cpu().numpy()


def sheet(pairs, pages, size, out):
    """Each row: page A with the square boxed, its crop, page B's match crop, page B boxed."""
    th, rows = 220, []
    for (pa, ia), (pb, ib), dist in pairs:
        row = Image.new("RGB", (th * 4 + 30, th + 24), (255, 255, 255))
        for col, (p, i) in enumerate(((pa, ia), (pa, ia), (pb, ib), (pb, ib))):
            a, gw = pages[p]["img"], pages[p]["gw"][size]
            y, x = (i // gw) * size, (i % gw) * size
            if col in (0, 3):
                im = Image.fromarray(a.astype(np.uint8)).convert("RGB")
                d = ImageDraw.Draw(im)
                d.rectangle([x, y, x + size, y + size], outline=(255, 0, 0), width=6)
                im.thumbnail((th, th))
            else:
                pad = size // 2
                im = Image.fromarray(a[max(0, y - pad):y + size + pad, max(0, x - pad):x + size + pad]
                                     .astype(np.uint8)).resize((th, th), Image.NEAREST).convert("RGB")
            row.paste(im, (col * (th + 10), 0))
        ImageDraw.Draw(row).text((4, th + 6), f"{pages[pa]['id']} vs {pages[pb]['id']}  rms {dist:.1f}", fill=(0, 0, 0))
        rows.append(row)
    if rows:
        full = Image.new("RGB", (rows[0].width, sum(r.height for r in rows)), (255, 255, 255))
        for k, r in enumerate(rows):
            full.paste(r, (0, k * r.height))
        full.save(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="/root/mm/data/pixel_dups.json")
    ap.add_argument("--figs", default="/root/mm/data/figs")
    ap.add_argument("--examples", type=int, default=8)
    args = ap.parse_args()
    os.makedirs(args.figs, exist_ok=True)
    dev = "cuda" if torch.cuda.is_available() else "cpu"

    paths = sorted(glob.glob(f"{DATA}/images/*.jpg"))
    chapters = sorted({os.path.basename(p)[:3] for p in paths})
    pages = [{"id": os.path.basename(p)[:8], "chap": chapters.index(os.path.basename(p)[:3]),
              "img": load(p), "gw": {}} for p in paths]

    res = {}
    for size in (32, 64, 128):
        feats, groups, owner, full = [], [], [], []
        cnt = defaultdict(int)
        for pi, pg in enumerate(pages):
            t, gh, gw = cut(pg["img"], size)
            pg["gw"][size] = gw
            std, mean = t.std(axis=(1, 2)), t.mean(axis=(1, 2))
            blank = (std < 4) & ((mean > 240) | (mean < 15))
            flat = (std < 4) & ~blank
            cnt["tiles"] += len(t)
            cnt["blank"] += int(blank.sum())
            cnt["flat"] += int(flat.sum())
            keep = ~(blank | flat)
            feats.append(shrink(t[keep], size))
            full.append(t[keep].astype(np.uint8))
            groups += [(pi, pg["chap"])] * int(keep.sum())
            owner += [(pi, int(i)) for i in np.nonzero(keep)[0]]
        x = np.concatenate(feats).astype(np.float32)
        full = torch.tensor(np.concatenate(full), device=dev)
        groups = np.array(groups)
        r = {"tiles": cnt["tiles"], "blank_pct": round(100 * cnt["blank"] / cnt["tiles"], 1),
             "flat_pct": round(100 * cnt["flat"] / cnt["tiles"], 1), "detail_tiles": len(x)}
        for scope in ("page", "chapter", "book"):
            d, arg = nearest(x, groups, scope, dev)
            r[scope] = {f"rms<={t}": round(100 * float((d <= t).mean()), 1) for t in THRESH}
            # Re-measure each best match at full resolution.
            fd = np.empty(len(x), dtype=np.float32)
            for s0 in range(0, len(x), 4096):
                a = full[s0:s0 + 4096].float()
                b = full[torch.tensor(arg[s0:s0 + 4096], device=dev)].float()
                fd[s0:s0 + 4096] = ((a - b) ** 2).mean(dim=(1, 2)).sqrt().cpu().numpy()
            r[scope + "_fullres"] = {f"rms<={t}": round(100 * float((fd <= t).mean()), 1) for t in THRESH}
            if scope == "book":
                m = fd <= 8
                ink = (full[torch.tensor(np.nonzero(m)[0], device=dev)].float() < 60).float().mean(dim=(1, 2)).cpu().numpy()
                paper = (full[torch.tensor(np.nonzero(m)[0], device=dev)].float() > 200).float().mean(dim=(1, 2)).cpu().numpy()
                n = max(1, len(ink))
                r["book_fullres_rms<=8_content"] = {
                    "ink>60%": round(100 * float((ink > 0.6).sum()) / n, 1),
                    "paper>60%": round(100 * float((paper > 0.6).sum()) / n, 1),
                    "mixed": round(100 * float(((ink <= 0.6) & (paper <= 0.6)).sum()) / n, 1)}
            if scope == "book":
                # Examples: verified cross-page matches, one per page pair. Two
                # sheets: any content, and "mixed" only (not mostly ink or paper).
                detail = x.std(1)
                fl = full.float()
                ink_all = (fl < 60).float().mean(dim=(1, 2)).cpu().numpy()
                pap_all = (fl > 200).float().mean(dim=(1, 2)).cpu().numpy()
                del fl
                order = np.argsort(fd - 0.05 * detail)
                for name, want in (("any", lambda i: True),
                                   ("mixed", lambda i: ink_all[i] <= 0.6 and pap_all[i] <= 0.6)):
                    used, pairs = set(), []
                    for i in order:
                        if fd[i] > 8 or len(pairs) >= args.examples:
                            break
                        a, b = owner[i], owner[int(arg[i])]
                        key = tuple(sorted((a[0], b[0])))
                        if key in used or detail[i] < 20 or not want(i):
                            continue
                        used.add(key)
                        pairs.append((a, b, float(fd[i])))
                    sheet(pairs, pages, size, f"{args.figs}/pixel_dups_{size}px_{name}.png")
        # Share of ALL tiles (blank and flat included) that have a near copy (rms<=8) in the book.
        r["any_repeat_pct_of_all"] = round(r["blank_pct"] + r["flat_pct"]
                                           + r["book_fullres"]["rms<=8"] * len(x) / cnt["tiles"], 1)
        res[size] = r
        print(size, json.dumps(r), flush=True)
    json.dump(res, open(args.out, "w"), indent=1)


if __name__ == "__main__":
    main()
