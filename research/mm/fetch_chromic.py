"""Download ChrOMIC manga page images (MangaDex links) as separate pages.
Writes images to /root/mm/data/chromic_pages/<chapter>/<file>.png and a
manifest of items -> local page paths. Polite: 4 parallel, retries."""
import json, os, time, concurrent.futures as cf, urllib.request
SRC="/root/mm/data/ChrOMIC/annotation_data.json"; OUT="/root/mm/data/chromic_pages"
d=json.load(open(SRC)); jobs={}; items=[]
for i,it in enumerate(d):
    m=it.get("meta") or {}
    us=[m[k] for k in sorted(m) if k.startswith("url") and isinstance(m[k],str)]
    if not us or "mangadex" not in us[0]: continue
    paths=[]
    for u in us:
        p=os.path.join(OUT,u.split("/")[4],u.split("/")[5].split("-")[0]+".png"); paths.append(p); jobs[p]=u
    items.append({"idx":i,"chapter":us[0].split("/")[4],"comic":it.get("comic_name"),"pages":paths,
                  "question":it["question"],"answer":it["answer"],
                  "distractors":[it.get("distractor%d"%k) for k in (1,2,3)]})
def get(p):
    if os.path.exists(p) and os.path.getsize(p)>0: return p,"cached"
    os.makedirs(os.path.dirname(p),exist_ok=True)
    for a in range(3):
        try:
            req=urllib.request.Request(jobs[p],headers={"User-Agent":"research-benchmark-fetch"})
            b=urllib.request.urlopen(req,timeout=30).read(); open(p,"wb").write(b); return p,"ok"
        except Exception as e: err=str(e); time.sleep(2*(a+1))
    return p,"FAIL "+err
ok=fail=0
with cf.ThreadPoolExecutor(4) as ex:
    for n,(p,s) in enumerate(ex.map(get,list(jobs)),1):
        if s.startswith("FAIL"): fail+=1; print(s,p,flush=True)
        else: ok+=1
        if n%50==0: print(f"{n}/{len(jobs)} ok={ok} fail={fail}",flush=True)
json.dump(items,open("/root/mm/data/chromic_manga_items.json","w"),ensure_ascii=False,indent=1)
print(f"finished: {ok} ok, {fail} failed, {len(items)} items",flush=True)
