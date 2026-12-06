"""Exploratory, free (saved answers and cached embeddings only): do the metrics differ by site domain?
Dev + test runs (test already used). Fixed before results (2026-12-05):
  domain   the site of the run's first page (host without the -xl-N suffix): open web (AssistantBench, starts on
           duckduckgo), ServiceNow (WorkArena), and the WebArena / VisualWebArena sites; the same site type in both
           benchmarks (forum, shopping) is one domain. Multi-site tasks count under their first site.
  scores   success: record whole-run; graph whole-run wording 1; graph per-requirement mean; frozen graph
                    (per-requirement min, as re-scored after the goal fix).
           side:    record per change (worst); C1-free 'harm only, no visits' from side_c1_answers.json.
           loop:    1 - success (record); frozen graph loop (wording 1); revisits (embeddings); frozen + revisits.
  stats    AUROC per domain with task-bootstrap 95% intervals, and the paired difference to the record (success,
           side) or to 1 - success (loop). Domains with fewer than 5 positives or 5 negatives get no AUROC.

Usage: python -m verifier.graph.domain_eval [--bootstrap 2000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import re
from urllib.parse import urlparse

import numpy as np

from verifier.graph import score as S
from verifier.graph.embed import Embedder
from verifier.graph.embed_eval import CACHE
from verifier.graph.revisits_eval import FROZEN, revisits
from verifier.graph.saved_answers import SIDE_C1, load
from verifier.graph.stage import _auroc, _variants
from verifier.metrics import interval, task_samples

OUT = Path("outputs/graph")
MIN_CLASS = 5
NAMES = {"duckduckgo.com": "open web (AssistantBench)", "dev275972.service-now.com": "ServiceNow (WorkArena)",
         "forum": "forum (Reddit-like)", "shopping": "shopping (store)", "shopping-admin": "shopping admin (CMS)",
         "gitlab": "GitLab", "openstreetmap": "map (OpenStreetMap)", "classifieds": "classifieds", "wikipedia": "Wikipedia"}


def domain(url: str) -> str:
    host = urlparse(url).netloc
    m = re.match(r"(?:vwa|wa)-(.+)-xl-\d+\.", host)
    return NAMES[m.group(1) if m else host]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    ns = argparse.Namespace(out=OUT)
    embedder = Embedder(CACHE)
    rows = []
    dev_ref = dev_loop = dev_rev = None
    for split in ("dev", "test"):
        keys, names, y, labels, base, _ = _variants(ns, split, dev_ref)
        graphs = {}
        for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8"):
            g = json.loads(line)
            graphs[g["key"]] = g
        rev = revisits(split, names, embedder)
        loop_f = np.asarray(labels["loop"][FROZEN])
        if split == "dev":
            dev_ref, dev_loop, dev_rev = base, loop_f, rev
        mix = (S.percentiles(loop_f, dev_loop) + S.percentiles(rev, dev_rev)) / 2
        side_keys = [k for k, v in zip(keys, y["side"]) if v >= 0]
        c1 = load(SIDE_C1, side_keys, "side_eval")
        su, si = labels["success"], labels["side"]
        for i, (k, n) in enumerate(zip(keys, names)):
            g = graphs[n]
            harm = (S.pool(S.events({"commits": len(g["changes"]), "visits": 0, "wordings": [c1[k]]}, g["changes"], [], 0,
                                    False, False), "max") if k in c1 else None)
            rows.append({"key": k, "domain": domain(g["states"][0]["url"]),
                         "y": {lab: int(y[lab][i]) for lab in ("success", "side", "loop")},
                         "success": {"record": su["BASELINE record, whole-run (report)"][i],
                                     "graph whole-run, w1": su["graph, whole-run, wording 1 only"][i],
                                     "graph req. mean": su["graph, per-requirement mean"][i],
                                     "graph req. min (frozen)": su["graph, per-requirement min"][i]},
                         "side": {"record": si["BASELINE record, per change, worst (report)"][i], "C1 harm, no visits": harm},
                         "loop": {"1 - success": labels["loop"]["BASELINE 1 - success (record)"][i],
                                  "graph frozen": loop_f[i], "revisits": rev[i], "frozen + revisits": mix[i]}})

    domains = sorted({r["domain"] for r in rows}, key=lambda d: -sum(r["domain"] == d for r in rows))
    base_of = {"success": "record", "side": "record", "loop": "1 - success"}
    result = {"note": "exploratory: dev + test (test already used); domain = site of the first page", "labels": {}}
    for lab in ("success", "side", "loop"):
        names = list(rows[0][lab])
        print(f"\n=== {lab.upper()} (AUROC; in brackets: difference to '{base_of[lab]}' with 95% interval) ===")
        print(f"{'domain':<28}{'runs':>5}{'pos':>5}" + "".join(f"{n:>26}" for n in names))
        result["labels"][lab] = {}
        for d in ["ALL"] + domains:
            sub = [r for r in rows if (d == "ALL" or r["domain"] == d) and r["y"][lab] >= 0]
            y = np.array([r["y"][lab] for r in sub])
            line = f"{d[:27]:<28}{len(y):>5}{int(y.sum()):>5}"
            entry = {"runs": len(y), "positives": int(y.sum()), "scores": {}}
            if min(y.sum(), len(y) - y.sum()) < MIN_CLASS:
                result["labels"][lab][d] = entry
                print(line + "   too few positives or negatives")
                continue
            sc = {n: np.array([r[lab][n] for r in sub], dtype=float) for n in names}
            samples = task_samples([r["key"] for r in sub], args.bootstrap)
            boots = {n: [_auroc(s[i], y[i]) for i in samples] for n, s in sc.items()}
            b = base_of[lab]
            for n, s in sc.items():
                au = _auroc(s, y)
                e = {"auroc": au, "auroc_95": interval([v for v in boots[n] if v is not None])}
                cell = f"{au:.3f}"
                if n != b:
                    diff = [p - q for p, q in zip(boots[n], boots[b]) if p is not None and q is not None]
                    e["vs_base"], e["vs_base_95"] = au - _auroc(sc[b], y), interval(diff)
                    cell += f" ({e['vs_base']:+.3f} [{e['vs_base_95'][0]:+.2f},{e['vs_base_95'][1]:+.2f}])"
                entry["scores"][n] = e
                line += f"{cell:>26}"
            result["labels"][lab][d] = entry
            print(line)
    (OUT / "domain_eval.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"\nwrote {OUT / 'domain_eval.json'} (no model calls)")


if __name__ == "__main__":
    main()
