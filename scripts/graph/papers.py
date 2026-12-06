import glob
import json
import re
import sys

rows = {}
LINE = re.compile(r"arxiv:(\d{4}\.\d{4,5}) \| (\d{4})-\d\d-\d\d \| ([^|\n]{5,220}) \| ([^\n]{3,160})")


def walk(obj):
    if isinstance(obj, dict):
        pid = obj.get("primaryId") or ""
        if isinstance(pid, str) and pid.startswith("arxiv:") and obj.get("title"):
            auth = obj.get("authors") or []
            if isinstance(auth, list):
                auth = ", ".join(a if isinstance(a, str) else a.get("name", "") for a in auth[:4])
            rows.setdefault(pid[6:], (str(obj.get("publishedDate") or obj.get("year") or "")[:4], obj["title"], str(auth)))
        for v in obj.values():
            walk(v)
    elif isinstance(obj, list):
        for v in obj:
            walk(v)
    elif isinstance(obj, str):
        for m in LINE.finditer(obj):
            rows.setdefault(m.group(1), (m.group(2), m.group(3).strip(), m.group(4).strip()))
        s = obj.strip()
        if s.startswith("{") and "primaryId" in s:
            try:
                walk(json.loads(s))
            except Exception:
                pass


for f in glob.glob(sys.argv[1] + "/*.jsonl"):
    for line in open(f, encoding="utf-8"):
        try:
            walk(json.loads(line))
        except Exception:
            pass
with open(sys.argv[2], "w", encoding="utf-8") as out:
    for k, v in sorted(rows.items()):
        out.write(f"{k} | {v[0]} | {v[1]} | {v[2]}\n")
print(len(rows))
