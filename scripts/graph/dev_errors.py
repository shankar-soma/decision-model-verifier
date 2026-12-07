import json, sys, types
from pathlib import Path
sys.path.insert(0, ".")
from verifier.graph.stage import _variants
args = types.SimpleNamespace(out=Path("outputs/graph"), split="dev", cleaned=None, bootstrap=0)
frozen = json.loads((args.out / "frozen_config.json").read_text(encoding="utf-8"))
keys, names, y, labels, base, review = _variants(args, "dev")
errs = {}
for label in labels:
    fname = next(n for n in labels[label] if n.strip() == frozen[label]["variant"])
    s = labels[label][fname]; t = frozen[label]["threshold"]
    fn = [(keys[i], round(float(s[i]), 3)) for i in range(len(keys)) if y[label][i] == 1 and s[i] < t]
    fp = [(keys[i], round(float(s[i]), 3)) for i in range(len(keys)) if y[label][i] == 0 and s[i] >= t]
    errs[label] = {"missed": fn, "false_alarm": fp, "positives": int((y[label] == 1).sum()), "runs": int((y[label] >= 0).sum())}
    print(label, "positives", errs[label]["positives"], "/", errs[label]["runs"], "| missed", len(fn), "| false alarms", len(fp))
union = {k for e in errs.values() for k, _ in e["missed"] + e["false_alarm"]}
print("distinct runs with any error:", len(union))
json.dump(errs, open(sys.argv[1], "w"), indent=1)
