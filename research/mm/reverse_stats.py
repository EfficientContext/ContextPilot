"""Re:Verse first look: pages per chapter, page token cost, and how much of
each page is characters / text boxes, and how often characters recur."""
import os, glob, collections, json, base64, sys
from PIL import Image
R="/root/mm/data/reverse/data"
names=["Elsa","Emilia","Felt","Fruit-Seller","Little-Girl","Puck","Reinhart","Rom","Subaru","Thug 1","Thug 2","Thug 3","dbox","sbox","tbox"]
TEXT={"dbox","sbox","tbox"}
pages=sorted(glob.glob(R+"/images/*.jpg"))
ch=collections.defaultdict(list)
for p in pages: ch[os.path.basename(p)[:3]].append(p)
print("chapters:",{k:len(v) for k,v in sorted(ch.items())})
sz=collections.Counter(Image.open(p).size for p in pages); print("image sizes:",sz.most_common(4))
def boxes(p):
    lp=R+"/labels/"+os.path.basename(p)[:-4]+".txt"
    out=[]
    for l in open(lp):
        f=l.split()
        if len(f)>=5: out.append((names[int(f[0])],*map(float,f[1:5])))
    return out
def cover(bs,W=200,H=300):
    g=bytearray(W*H)
    for _,x,y,w,h in bs:
        for yy in range(max(0,int((y-h/2)*H)),min(H,int((y+h/2)*H))):
            for xx in range(max(0,int((x-w/2)*W)),min(W,int((x+w/2)*W))): g[yy*W+xx]=1
    return sum(g)/(W*H)
chars_area=[];text_area=[];per_char=collections.Counter();n_char_boxes=collections.Counter()
seq=[]
for k in sorted(ch):
    prev=None
    for p in ch[k]:
        b=boxes(p); cs={n for n,*_ in b if n not in TEXT}
        chars_area.append(cover([x for x in b if x[0] not in TEXT])); text_area.append(cover([x for x in b if x[0] in TEXT]))
        for n in cs: per_char[n]+=1
        for n,*_ in b:
            if n not in TEXT: n_char_boxes[n]+=1
        if prev is not None: seq.append(len(cs&prev)/max(1,len(cs|prev)) if (cs or prev) else 1.0)
        prev=cs
N=len(pages); avg=lambda a:100*sum(a)/len(a)
print(f"share of page covered by character boxes: {avg(chars_area):.0f}%  by text boxes: {avg(text_area):.0f}%  neither: {100-avg([min(1,a+b) for a,b in zip(chars_area,text_area)]):.0f}% (upper bound, boxes may overlap)")
print("pages each character appears on (of",N,"):",{n:per_char[n] for n,_ in per_char.most_common()})
print("character appearances (boxes):",dict(n_char_boxes.most_common()))
print(f"next page shares characters with previous (Jaccard of who appears): mean {avg(seq):.0f}%")
