"""Usage: python scripts/graph/rebuild_dev.py <cleaned trajectories folder>

Rebuild every dev graph from the raw trajectory files and compare with outputs/graph/graphs_dev.jsonl."""
import json
import sys
from pathlib import Path

sys.path.insert(0, ".")
from verifier.data import find_files
from verifier.graph.build import build_graph

saved = {}
for line in open("outputs/graph/graphs_dev.jsonl", encoding="utf-8"):
    g = json.loads(line)
    saved[tuple(g["key"].split("|"))] = g["hash"]
if len(sys.argv) != 2:
    sys.exit("usage: python scripts/graph/rebuild_dev.py <cleaned trajectories folder>")
files = find_files(Path(sys.argv[1]))
same = diff = missing = 0
for n, (key, h) in enumerate(saved.items(), 1):
    if key not in files:
        missing += 1
        continue
    g = build_graph(json.loads(files[key].read_text(encoding="utf-8")))
    if g["hash"] == h:
        same += 1
    else:
        diff += 1
        print("DIFFERENT", "|".join(key))
    if n % 50 == 0:
        print(f"{n}/{len(saved)}", flush=True)
print(f"dev graphs: {same} identical, {diff} different, {missing} without a trajectory file")
