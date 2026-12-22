# load every page image once after a server restart, so waits are comparable
import base64, json, time, uuid
from collections import defaultdict
from openai import OpenAI
c = OpenAI(base_url="http://localhost:8000/v1", api_key="EMPTY", timeout=600); m = c.models.list().data[0].id
by = defaultdict(list)
for x in map(json.loads, open("/root/mm/data/reverse_captions.jsonl")): by[x["chapter"]].append(x["file"])
t = time.time()
for ch, fs in sorted(by.items()):
    c.chat.completions.create(model=m, max_tokens=1, temperature=0, messages=[{"role": "user", "content": [{"type": "text", "text": f"[warm {uuid.uuid4().hex[:8]}]"}] + [{"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + base64.b64encode(open(f, "rb").read()).decode()}} for f in fs]}])
print(f"warmed in {time.time() - t:.0f}s", flush=True)
