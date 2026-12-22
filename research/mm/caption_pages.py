"""Caption every Re:Verse page with Qwen so pages can be searched as text.

Each page gets a short description (who appears, what happens, key dialogue).
The character names from the dataset's box labels are stored next to it as
`labels`, so a retriever can use either the model's words or the annotations.

Run on the GPU box:
    /root/vllm/bin/python caption_pages.py --out /root/mm/data/reverse_captions.jsonl
Resumes: pages already in --out are skipped.
"""
import argparse, asyncio, base64, glob, json, os, time

from openai import AsyncOpenAI

MODEL = "Qwen/Qwen3.8-27B-FP8"
DATA = "/root/mm/data/reverse/data"
NAMES = ["Elsa", "Emilia", "Felt", "Fruit-Seller", "Little-Girl", "Puck", "Reinhart",
         "Rom", "Subaru", "Thug 1", "Thug 2", "Thug 3", "dbox", "sbox", "tbox"]
TEXT_BOXES = {"dbox", "sbox", "tbox"}
PROMPT = ("This is one page of the manga 'Re:Zero - Starting Life in Another World'. "
          "Describe it so it can be found by search: who appears (use character names "
          "if you can tell), where it happens, what happens, and the key dialogue. "
          "3 to 5 sentences, plain text.")


def page_id(path):
    """'001_0006_png.rf.<hash>.jpg' -> '001_0006'."""
    return os.path.basename(path)[:8]


def labels_of(path):
    lp = f"{DATA}/labels/{os.path.basename(path)[:-4]}.txt"
    found = set()
    for line in open(lp):
        f = line.split()
        if f and NAMES[int(f[0])] not in TEXT_BOXES:
            found.add(NAMES[int(f[0])])
    return sorted(found)


async def caption(client, sem, path):
    b64 = base64.b64encode(open(path, "rb").read()).decode()
    async with sem:
        t = time.time()
        r = await client.chat.completions.create(
            model=MODEL, temperature=0, max_tokens=300,
            messages=[{"role": "user", "content": [
                {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                {"type": "text", "text": PROMPT}]}],
            extra_body={"chat_template_kwargs": {"enable_thinking": False}})
    return {"page": page_id(path), "chapter": page_id(path)[:3], "file": path,
            "caption": (r.choices[0].message.content or "").strip(),
            "labels": labels_of(path), "prompt_tokens": r.usage.prompt_tokens,
            "latency_s": round(time.time() - t, 2)}


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=32)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    args = ap.parse_args()
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["page"] for l in open(args.out)}
    pages = [p for p in sorted(glob.glob(f"{DATA}/images/*.jpg")) if page_id(p) not in done]
    print(f"{len(pages)} pages to caption ({len(done)} already done)", flush=True)
    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY")
    sem = asyncio.Semaphore(args.concurrency)
    with open(args.out, "a") as f:
        for n, fut in enumerate(asyncio.as_completed([caption(client, sem, p) for p in pages]), 1):
            f.write(json.dumps(await fut, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0:
                print(f"{n}/{len(pages)}", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
