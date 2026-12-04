"""Keep only the generated questions that really need several pages.

Why open answers and not multiple choice: in a trial, Qwen wrote the right
option as the longest, most detailed one, so the model picked it with NO pages
4 times out of 5. So we drop the options. The model writes a short answer and
a second call (the "judge") compares it with the reference answer (the right
option Qwen wrote).

Each question is answered (thinking off, temperature 0) under three setups:
  none     no pages at all          (should fail: no guessing from story knowledge)
  single   each evidence page alone (should fail: one page is not enough)
  all      all evidence pages       (should pass: the question is answerable)
The judge scores 0 (wrong or "cannot tell"), 1 (some main points) or 2 (all
main points); only 2 counts as right. Kept as "multi_page" when right with all
evidence pages, scored 0 with no pages, and not right with any single evidence
page alone.

    /root/vllm/bin/python check_questions.py --raw /root/mm/data/reverse_questions_raw.jsonl \
        --out /root/mm/data/reverse_questions_checked.jsonl
"""
import argparse, asyncio, base64, json, os, re

from openai import AsyncOpenAI

MODEL = "Qwen/Qwen3.8-27B-FP8"
CAPTIONS = "/root/mm/data/reverse_captions.jsonl"
NO_THINK = {"chat_template_kwargs": {"enable_thinking": False}}


def answer_text(q):
    return (f"Question about the manga 'Re:Zero - Starting Life in Another World': {q['question']}\n"
            "Answer in one short sentence, using only what the pages show. "
            "If the pages do not show it, say you cannot tell.")


def judge_text(q, response):
    return (f"Question: {q['question']}\nReference answer: {q['reference']}\n"
            f"Response: {response}\n\n"
            "Score the response against the reference:\n"
            "2 = gets all the main points of the reference right (wording, small details "
            "or extra correct detail may differ)\n"
            "1 = gets only some of the main points right\n"
            "0 = wrong, contradicts the reference, or says it cannot tell\n"
            "Reply with the digit only.")


def score_of(text):
    m = re.match(r"\s*([012])", text or "")
    return int(m.group(1)) if m else 0


def is_yes(text):
    """Correct = score 2 (all main points right)."""
    return score_of(text) == 2


def image_parts(pages, files):
    return [{"type": "image_url", "image_url": {
        "url": "data:image/jpeg;base64," + base64.b64encode(open(files[p], "rb").read()).decode()}}
        for p in pages]


def usable(item):
    """Questions that only make sense with options ('which of the following') are dropped."""
    return not re.search(r"\b(following|these options|the options)\b", item["question"], re.I)


async def ask(client, sem, q, pages, files):
    async with sem:
        r = await client.chat.completions.create(
            model=MODEL, temperature=0, max_tokens=120, extra_body=NO_THINK,
            messages=[{"role": "user", "content": image_parts(pages, files) + [
                {"type": "text", "text": answer_text(q)}]}])
        resp = (r.choices[0].message.content or "").strip()
        j = await client.chat.completions.create(
            model=MODEL, temperature=0, max_tokens=3, extra_body=NO_THINK,
            messages=[{"role": "user", "content": judge_text(q, resp)}])
    return score_of(j.choices[0].message.content), resp


async def check(client, sem, q, files):
    (none, r_none), (all_ev, r_all), *single = await asyncio.gather(
        ask(client, sem, q, [], files), ask(client, sem, q, q["evidence"], files),
        *[ask(client, sem, q, [p], files) for p in q["evidence"]])
    q = dict(q, score_none=none, score_all=all_ev, score_single=[s for s, _ in single],
             resp_none=r_none, resp_all=r_all)
    q.update(ok_none=none == 2, ok_all=all_ev == 2, ok_single=[s == 2 for s in q["score_single"]])
    q["multi_page"] = q["ok_all"] and q["score_none"] == 0 and not any(q["ok_single"])
    return q


async def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--concurrency", type=int, default=64)
    ap.add_argument("--base-url", default="http://localhost:8000/v1")
    args = ap.parse_args()

    files = {json.loads(l)["page"]: json.loads(l)["file"] for l in open(CAPTIONS)}
    qs = []
    for line in open(args.raw):
        for item in json.loads(line)["items"]:
            qs.append(dict(item, reference=item["options"][item["answer"]]))
    for i, q in enumerate(qs):
        q["qid"] = f"{q['chapter']}_{i:04d}"
    qs = [q for q in qs if usable(q)]
    done = set()
    if os.path.exists(args.out):
        done = {json.loads(l)["qid"] for l in open(args.out)}
    qs = [q for q in qs if q["qid"] not in done]
    print(f"{len(qs)} questions to check ({len(done)} done)", flush=True)

    client = AsyncOpenAI(base_url=args.base_url, api_key="EMPTY", timeout=1800)
    sem = asyncio.Semaphore(args.concurrency)
    kept = 0
    with open(args.out, "a") as f:
        for n, fut in enumerate(asyncio.as_completed([check(client, sem, q, files) for q in qs]), 1):
            q = await fut
            kept += q["multi_page"]
            f.write(json.dumps(q, ensure_ascii=False) + "\n")
            f.flush()
            if n % 25 == 0 or n == len(qs):
                print(f"{n}/{len(qs)} checked, {kept} multi-page", flush=True)


if __name__ == "__main__":
    asyncio.run(main())
