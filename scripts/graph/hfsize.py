import json, re, sys, urllib.request, collections
url = "https://huggingface.co/api/datasets/McGill-NLP/agent-reward-bench/tree/main?recursive=true"
tot = collections.Counter(); n = collections.Counter(); pages = 0
while url:
    with urllib.request.urlopen(url) as r:
        data = json.load(r); link = r.headers.get("Link") or ""
    pages += 1
    for f in data:
        if f.get("type") == "file":
            top = f["path"].split("/")[0]
            tot[top] += f.get("size", 0); n[top] += 1
    m = re.search(r'<([^>]+)>;\s*rel="next"', link)
    url = m.group(1) if m else None
print("pages", pages)
for k in sorted(tot): print(k, n[k], "files", round(tot[k]/1e6, 1), "MB")
print("TOTAL without screenshots", round(sum(v for k, v in tot.items() if k != "screenshots")/1e6, 1), "MB",
      sum(v for k, v in n.items() if k != "screenshots"), "files")
