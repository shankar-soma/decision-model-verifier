import csv, json, re, sys, urllib.request
root = sys.argv[1]
part = {r["task_id"]: r["split"] for r in csv.DictReader(open(root + "/data/official_splits.csv", encoding="utf-8-sig"))}
runs = set()
for r in csv.DictReader(open(root + "/data/annotations.csv", encoding="utf-8-sig")):
    if part.get(r["task_id"].replace(".resized", "").replace(".improved", "")) == "dev":
        runs.add((r["benchmark"], r["task_id"], r["model_name"]))
url = "https://huggingface.co/api/datasets/McGill-NLP/agent-reward-bench/tree/main/cleaned?recursive=true"
files = []
while url:
    with urllib.request.urlopen(url) as resp:
        data = json.load(resp); link = resp.headers.get("Link") or ""
    files += [f for f in data if f.get("type") == "file"]
    m = re.search(r'<([^>]+)>;\s*rel="next"', link); url = m.group(1) if m else None
json.dump(files, open("cleaned_listing.json", "w"))
dev = []
for f in files:
    p = f["path"].split("/")
    if len(p) == 5 and p[4].endswith(".json"):
        key = (p[1], p[4][:-5], p[2])
        if key in runs: dev.append(f)
print("dev runs annotated", len(runs), "| dev files matched", len(dev), "| size", round(sum(f["size"] for f in dev)/1e9, 2), "GB",
      "| largest", round(max(f["size"] for f in dev)/1e6), "MB")
print("unmatched dev runs", len(runs - {(f["path"].split("/")[1], f["path"].split("/")[4][:-5], f["path"].split("/")[2]) for f in dev}))
