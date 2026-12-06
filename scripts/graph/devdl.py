import csv, json, os, sys, time, urllib.request
repo, listing, out = sys.argv[1], sys.argv[2], sys.argv[3]
part = {r["task_id"]: r["split"] for r in csv.DictReader(open(repo + "/data/official_splits.csv", encoding="utf-8-sig"))}
runs = {(r["benchmark"], r["task_id"], r["model_name"]) for r in csv.DictReader(open(repo + "/data/annotations.csv", encoding="utf-8-sig"))
        if part.get(r["task_id"].replace(".resized", "").replace(".improved", "")) == "dev"}
files = [f for f in json.load(open(listing)) if len(f["path"].split("/")) == 5
         and (f["path"].split("/")[1], f["path"].split("/")[4][:-5], f["path"].split("/")[2]) in runs]
base = "https://huggingface.co/datasets/McGill-NLP/agent-reward-bench/resolve/main/"
done = bad = 0
for i, f in enumerate(files, 1):
    dest = os.path.join(out, *f["path"].split("/"))
    if os.path.exists(dest) and os.path.getsize(dest) == f["size"]:
        done += 1; continue
    os.makedirs(os.path.dirname(dest), exist_ok=True)
    for attempt in range(4):
        try:
            tmp = os.path.join(out, "_download.part")
            with urllib.request.urlopen(base + urllib.request.quote(f["path"]), timeout=120) as r, open(tmp, "wb") as w:
                while chunk := r.read(1 << 20): w.write(chunk)
            if os.path.getsize(tmp) != f["size"]: raise IOError("size mismatch")
            os.replace(tmp, dest); done += 1; break
        except Exception as e:
            print("retry", f["path"], e, flush=True); time.sleep(5 * (attempt + 1))
    else:
        bad += 1
    if i % 20 == 0: print(f"{i}/{len(files)} ok={done} failed={bad}", flush=True)
print(f"FINISHED {len(files)} files: ok={done} failed={bad}", flush=True)
