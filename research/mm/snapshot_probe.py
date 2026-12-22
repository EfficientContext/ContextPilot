"""What does vLLM reuse when only the START of two prompts matches?

Sends small prompts built from groups of 6 pages and prints the prompt tokens
that came from the cache. A..E are different groups of one chapter.

    1  A B    first time
    2  A C    shares only A with 1. End-only saving: 0. Periodic saving: about A
    3  A D    shares only A. A state saved where 2 split off would show here
    4  A B    same as 1: whole prompt should come from the cache
    5  C A    A was seen, but not at the start: 0 expected

    /root/vllm/bin/python snapshot_probe.py
"""
import argparse, base64, json, time, uuid

from openai import OpenAI

DATA = "/root/mm/data"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--chapter", default="009")
    ap.add_argument("--size", type=int, default=6)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    args = ap.parse_args()
    client = OpenAI(base_url=args.base_url, api_key="EMPTY", timeout=600)
    model = client.models.list().data[0].id
    caps = sorted((c for c in map(json.loads, open(f"{DATA}/reverse_captions.jsonl"))
                   if c["chapter"] == args.chapter), key=lambda c: c["page"])
    img = [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(
        open(c["file"], "rb").read()).decode()}} for c in caps]
    group = {n: img[i * args.size:(i + 1) * args.size] for i, n in enumerate("ABCDE")}
    # load the image cache first so waits compare the language model only
    tag = lambda: {"type": "text", "text": f"[run {uuid.uuid4().hex[:8]}] Pages from a manga follow."}
    ask = lambda n: {"type": "text", "text": f"Question {n}: how many people are on the last page? One number."}

    def send(head, names, n):
        t = time.time()
        r = client.chat.completions.create(
            model=model, temperature=0, max_tokens=1,
            extra_body={"chat_template_kwargs": {"enable_thinking": False}},
            messages=[{"role": "user", "content": [head, *[x for g in names for x in group[g]], ask(n)]}])
        det = r.usage.prompt_tokens_details
        return r.usage.prompt_tokens, (det.cached_tokens if det else 0) or 0, time.time() - t

    for g in "ABCD":
        send(tag(), g, 0)
    for rep in range(2):
        head = tag()
        only_a = send(tag(), "A", 0)[0]
        print(f"run {rep + 1} (group A is about {only_a} tokens)")
        for n, names in enumerate(("AB", "AC", "AD", "AB", "CA"), 1):
            p, c, s = send(head, names, n)
            print(f"  {n}  {' '.join(names)}  prompt {p:6d}  cached {c:6d}  {s:5.2f}s", flush=True)


if __name__ == "__main__":
    main()
