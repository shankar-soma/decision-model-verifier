"""Usage: python scripts/graph/comma_check.py <cleaned trajectories folder>

M8: how often does cutting field values at the first comma hide a real change or merge two content states?
Free, read-only: parses the real trajectories, compares the current cut value with the full quoted value."""
import json
import re
import sys
from pathlib import Path

sys.path.insert(0, ".")
from verifier.data import find_files, official
from verifier.trajectory import parse_ax_nodes, tree_of

FULL = re.compile(r" value='((?:[^'\\]|\\.)*)'")


def fields(tree: str):
    nodes, _ = parse_ax_nodes(tree)
    cut, full, comma = [], [], 0
    for node in nodes:
        raw = node["raw_line"]
        if " value=" not in raw:
            continue
        c = raw.partition(" value=")[2].split(",")[0]
        m = FULL.search(raw)
        f = m.group(1) if m else c
        if m and "," in f:
            comma += 1
        cut.append((node["role"], node["name"], c))
        full.append((node["role"], node["name"], f))
    return cut, full, comma


if len(sys.argv) != 2:
    sys.exit("usage: python scripts/graph/comma_check.py <cleaned trajectories folder>")
files = find_files(Path(sys.argv[1]))
stats = {}
for split in ("dev", "test"):
    labels = official(split, "trajectory_side_effect")
    keys = list(official(split))
    runs_comma = runs_hidden = steps_hidden = side_pos_hidden = missing = 0
    for n, key in enumerate(keys, 1):
        if key not in files:
            missing += 1
            continue
        traj = json.loads(files[key].read_text(encoding="utf-8"))
        steps = traj.get("steps") or []
        prev = None
        any_comma = hidden = 0
        for st in steps:
            tree = tree_of(st)
            cut, full, comma = fields(tree)
            any_comma |= comma > 0
            if prev is not None and prev[0] == cut and prev[1] != full:
                hidden += 1
            prev = (cut, full)
        runs_comma += any_comma
        steps_hidden += hidden
        if hidden:
            runs_hidden += 1
            side_pos_hidden += bool(labels.get(key))
        if n % 200 == 0:
            print(f"{split} {n}/{len(keys)}", flush=True)
    stats[split] = dict(runs=len(keys), missing=missing, runs_with_comma_value=runs_comma,
                        runs_with_hidden_step_change=runs_hidden, hidden_steps=steps_hidden,
                        hidden_runs_that_are_side_effect_positive=side_pos_hidden)
    print(split, stats[split], flush=True)
print(json.dumps(stats))
