import json
from pathlib import Path

G = Path("outputs/graph")
B = G / "prefix_backup"


def show(name, getter):
    old, new = json.loads((B / name).read_text(encoding="utf-8")), json.loads((G / name).read_text(encoding="utf-8"))
    print(f"\n=== {name}")
    for n, a, b in getter(old, new):
        print(f"  {n[:66]:<66} {a} -> {b}")


def fmt(v):
    if not isinstance(v, dict):
        return v
    s = f"{v['auroc']:.3f}" if v.get("auroc") is not None else "  -  "
    for k in ("vs_report", "vs_record", "vs_c1", "vs_base", "vs_A", "vs_old_whole_w1", "diff_vs_report"):
        if k in v and isinstance(v[k], (int, float)):
            ci = v.get(k + "_95")
            s += f" {k} {v[k]:+.3f}" + (f" [{ci[0]:+.3f},{ci[1]:+.3f}]" if ci else "")
    for k in ("cv_f1", "cv_f1_mean"):
        if k in v:
            s += f" F1 {100 * v[k]:.1f}"
    return s


def variants(o, n):
    for k in n["variants"]:
        yield k, fmt(o["variants"].get(k, {})) if k in o["variants"] else "(new)", fmt(n["variants"][k])


for f in ("loop_eval_c1.json", "contract_eval.json", "checklist_eval_v7.json"):
    show(f, variants)

o = json.loads((B / "render_eval_v1.json").read_text(encoding="utf-8"))
n = json.loads((G / "render_eval_v1.json").read_text(encoding="utf-8"))
print("\n=== render_eval_v1.json keys", list(n.keys()))
print(json.dumps(n["variants"], indent=0)[:3000])
print("OLD", json.dumps(o["variants"], indent=0)[:3000])
print("record", n.get("record"), "| old", o.get("record"))
f = json.loads((G / "free_eval.json").read_text(encoding="utf-8"))
fo = json.loads((B / "free_eval.json").read_text(encoding="utf-8"))
print("\n=== free_eval success", json.dumps(f["success"], indent=0)[:2500])
print("OLD free success", json.dumps(fo["success"], indent=0)[:2500])
print("side", json.dumps(f["side"], indent=0)[:1200])
