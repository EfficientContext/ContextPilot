"""Re:Verse: token cost per page, and a whole chapter in one prompt."""
import glob, base64, time, collections, os
from openai import OpenAI
c=OpenAI(base_url="http://localhost:8000/v1",api_key="EMPTY"); M="Qwen/Qwen3.8-27B-FP8"
R="/root/mm/data/reverse/data/images"
pages=sorted(glob.glob(R+"/*.jpg")); ch=collections.defaultdict(list)
for p in pages: ch[os.path.basename(p)[:3]].append(p)
img=lambda p:{"type":"image_url","image_url":{"url":"data:image/jpeg;base64,"+base64.b64encode(open(p,"rb").read()).decode()}}
def ask(content,mt=1):
    t=time.time(); r=c.chat.completions.create(model=M,messages=[{"role":"user","content":content}],temperature=0,max_tokens=mt,extra_body={"chat_template_kwargs":{"enable_thinking":False}})
    return r.choices[0].message.content, r.usage.prompt_tokens, time.time()-t
_,t0,_=ask([{"type":"text","text":"Hi"}])
print("tokens per page:",[ask([img(p),{"type":"text","text":"Hi"}])[1]-t0 for p in pages[:3]],flush=True)
for k in ("003","005"):
    a,t,s=ask([img(p) for p in ch[k]]+[{"type":"text","text":"Summarize what happens in this chapter in 3 sentences. Name the characters."}],200)
    print(f"chapter {k}: {len(ch[k])} pages, {t} prompt tokens, {s:.1f}s\n  {a.strip()[:600]}",flush=True)
a,t,s=ask([img(p) for p in ch["005"]]+[{"type":"text","text":"Hi"}],1)
print(f"same chapter 005 sent again: {s:.1f}s (prefix cache reuse of the images)",flush=True)
