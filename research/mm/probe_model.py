"""First check that Qwen3.8-27B-FP8 reads manga pages on this box.
1) token cost of one page  2) 2-page multiple-choice accuracy on ChrOMIC
3) one prompt with a whole chapter of pages."""
import json, base64, random, collections, sys, time
from openai import OpenAI
c=OpenAI(base_url="http://localhost:8000/v1",api_key="EMPTY"); M="Qwen/Qwen3.8-27B-FP8"
items=json.load(open("/root/mm/data/chromic_manga_items.json"))
def img(p): return {"type":"image_url","image_url":{"url":"data:image/png;base64,"+base64.b64encode(open(p,"rb").read()).decode()}}
def ask(content,max_tokens=8):
    r=c.chat.completions.create(model=M,messages=[{"role":"user","content":content}],temperature=0,max_tokens=max_tokens,
        extra_body={"chat_template_kwargs":{"enable_thinking":False}})
    return r.choices[0].message.content or "", r.usage.prompt_tokens
# 1) cost of a page
_,t0=ask([{"type":"text","text":"Hi"}],1)
costs=[]
for it in items[:5]:
    _,t=ask([img(it["pages"][0]),{"type":"text","text":"Hi"}],1); costs.append(t-t0)
print("tokens per page (5 pages):",costs,flush=True)
# 2) 2-page MCQ
by=collections.defaultdict(list)
for it in items: by[it["chapter"]].append(it)
pick=[it for ch in sorted(by,key=lambda k:-len(by[k]))[:10] for it in by[ch]]
right=0; n=0; t1=time.time()
for it in pick:
    opts=[it["answer"]]+[x for x in it["distractors"] if x]; rnd=random.Random(it["idx"]); rnd.shuffle(opts)
    gold="ABCD"[opts.index(it["answer"])]
    q=it["question"]+"\n"+"\n".join(f"{L}. {o}" for L,o in zip("ABCD",opts))+"\nAnswer with only the letter."
    a,_=ask([img(p) for p in it["pages"]]+[{"type":"text","text":q}],4)
    n+=1; right+= a.strip()[:1].upper()==gold
print(f"2-page MCQ: {right}/{n} correct ({100*right/n:.1f}%), chance 25%, {time.time()-t1:.0f}s",flush=True)
# 3) whole chapter in one prompt
ch=max(by,key=lambda k:len(by[k])); pages=sorted({p for it in by[ch] for p in it["pages"]})
it=by[ch][0]; opts=[it["answer"]]+[x for x in it["distractors"] if x]; random.Random(0).shuffle(opts)
q=it["question"]+"\n"+"\n".join(f"{L}. {o}" for L,o in zip("ABCD",opts))+"\nAnswer with only the letter."
gold="ABCD"[opts.index(it["answer"])]; t1=time.time(); a,t=ask([img(p) for p in pages]+[{"type":"text","text":q}],4)
print(f"whole chapter: {len(pages)} pages, {t} prompt tokens, {time.time()-t1:.1f}s, answered {a.strip()!r}, gold {gold}",flush=True)
# how much repeats across a chapter s questions
tot=sum(len(it["pages"]) for it in by[ch]); print(f"chapter {ch[:8]}: {len(by[ch])} questions send {tot} page images, only {len(pages)} distinct -> {100*(1-len(pages)/tot):.0f}% of page images are repeats",flush=True)
