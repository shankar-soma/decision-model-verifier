"""Exploratory, free (no Jev, no new embeddings): the midterm report's looping rules re-run on the official split.
Test was already used, so these numbers are exploratory (a further use of test). Fixed before results (2026-12-05):
  source    revisits, max_state_visits and repeated_ngrams come from results/main/runs.jsonl (Stage 1 saved them
            for all 1,301 runs with trajectory.loop_features); the test trajectory files are no longer on disk.
            Stalls are not saved, so they are computed from the dev files only, and the dev files are also used to
            check that the saved features match. If dev selects stalls, the script stops.
  features  as in the midterm report (Sec. 4.3): state = URL + SHA-1 of the
            AX-tree text with element ids removed (trajectory.state_signature);
            stalls = steps whose state equals the previous state; revisits = steps whose state equals an earlier,
            non-adjacent state; max_state_visits; repeated_ngrams = 3-grams of type:role:name tokens occurring
            more than once (trajectory.loop_features).
  rules     (1) the midterm rule as reported, repeated_ngrams >= 1 (nothing tuned);
            (2) the midterm selection re-run on official dev: feature >= k for the four features and k = 1..10,
                best dev F1 (ties: midterm feature order, then smaller k), scored once on test.
  compared  detector (a) (graph baseline), the frozen graph loop variant (wording 1 only), revisits (embeddings).
            Their cut-offs are the dev F1 cut-offs, as in revisits_eval.
  stats     P/R/F1 at the rule; AUROC with the raw feature count as score; task-bootstrap paired 95% intervals.

Usage: python -m verifier.graph.midterm_loop --cleaned trajectories/cleaned [--bootstrap 2000]
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys

import numpy as np

from verifier.data import ROOT, find_files, read_jsonl
from verifier.graph.embed import Embedder
from verifier.graph.embed_eval import CACHE
from verifier.graph.revisits_eval import FROZEN, revisits
from verifier.graph.stage import _auroc, _variants
from verifier.metrics import best_threshold, interval, prf, task_samples
from verifier.trajectory import loop_features, parse_trajectory, state_signature

OUT = Path("outputs/graph")
DETECTOR_A = "BASELINE detector (a) alone, no Jev"
FEATURES = ("revisits", "stalls", "repeated_ngrams", "max_state_visits")  # midterm order


def saved_features() -> dict[tuple, dict[str, int]]:
    """revisits, max_state_visits, repeated_ngrams as saved by Stage 1 (log1p of trajectory.loop_features)."""
    out = {}
    for r in read_jsonl(ROOT / "results" / "main" / "runs.jsonl"):
        out[tuple(r["key"])] = {f: int(round(math.expm1(r["features"][f]))) for f in FEATURES if f != "stalls"}
    return out


def file_features(path: Path) -> dict[str, int]:
    data = json.loads(path.read_text(encoding="utf-8"))
    steps = data["steps"]
    loops = loop_features(steps, parse_trajectory(data))
    sigs = [state_signature(s) for s in steps]
    loops["stalls"] = sum(1 for i in range(1, len(sigs)) if sigs[i] == sigs[i - 1])
    return {f: int(loops[f]) for f in FEATURES}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--cleaned", type=Path, required=True)
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    files, saved = find_files(args.cleaned), saved_features()
    embedder = Embedder(CACHE)
    ns = argparse.Namespace(out=OUT)
    data = {}
    for split in ("dev", "test"):
        ref = data["dev"]["base"] if split == "test" else None
        keys, names, y, labels, base, _ = _variants(ns, split, ref)
        has = y["loop"] >= 0
        keys = [k for k, h in zip(keys, has) if h]
        names = [n for n, h in zip(names, has) if h]
        feats = [dict(saved[tuple(k)]) for k in keys]
        if split == "dev":  # stalls are not saved; dev files exist, test files do not (see module note)
            missing = [k for k in keys if tuple(k) not in files]
            if missing:
                sys.exit(f"{len(missing)} dev trajectory files not found, e.g. {missing[:2]}")
            for k, r in zip(keys, feats):
                ff = file_features(files[tuple(k)])
                bad = [f for f in FEATURES if f != "stalls" and ff[f] != r[f]]
                if bad:
                    sys.exit(f"{k}: file features {bad} differ from runs.jsonl ({ff} vs {r})")
                r["stalls"] = ff["stalls"]
        else:
            for r in feats:
                r["stalls"] = -1  # unknown on test; used only if dev selects stalls, which exits below
        loop = {k: np.asarray(v)[has] for k, v in labels["loop"].items()}
        data[split] = {"keys": keys, "y": y["loop"][has], "base": base,
                       "feat": {f: np.array([r[f] for r in feats], dtype=float) for f in FEATURES},
                       "frozen": loop[FROZEN], "a": loop[DETECTOR_A], "revisits": revisits(split, names, embedder)}
        print(f"{split}: {len(keys)} runs with a looping label, {int(data[split]['y'].sum())} looping")
    dev, test = data["dev"], data["test"]

    # ---- midterm selection on official dev
    grid = []
    for fi, f in enumerate(FEATURES):
        for k in range(1, 11):
            grid.append({"feature": f, "k": k, "order": (fi, k), **prf(dev["feat"][f] >= k, dev["y"])})
    best = max(grid, key=lambda r: (r["f1"], -r["order"][0], -r["order"][1]))
    print(f"dev selection: {best['feature']} >= {best['k']} (dev F1 {100 * best['f1']:.1f})")
    if best["feature"] == "stalls":
        sys.exit("dev selected stalls, which cannot be computed on test without the test trajectory files; stopping")

    # ---- decisions and scores on both splits
    def rows(d: dict) -> dict[str, tuple[np.ndarray, np.ndarray]]:
        """name -> (decision, score)"""
        out = {"midterm rule as reported: repeated_ngrams >= 1": (d["feat"]["repeated_ngrams"] >= 1, d["feat"]["repeated_ngrams"]),
               f"midterm selection on dev: {best['feature']} >= {best['k']}": (d["feat"][best["feature"]] >= best["k"], d["feat"][best["feature"]])}
        for name, key in (("detector (a), no model", "a"), ("revisits (embeddings, no Jev)", "revisits"),
                          ("FROZEN: graph loop, wording 1 only", "frozen")):
            cut = best_threshold(dev[key], dev["y"])
            out[name] = (d[key] >= cut, d[key])
        return out

    r_dev, r_test, y = rows(dev), rows(test), test["y"]
    samples = task_samples(test["keys"], args.bootstrap)
    refs = ("detector (a), no model", "FROZEN: graph loop, wording 1 only", "revisits (embeddings, no Jev)")
    boot = {n: {"auroc": [_auroc(s[i], y[i]) for i in samples], "f1": [prf(p[i], y[i])["f1"] for i in samples]}
            for n, (p, s) in r_test.items()}
    result = {"note": "exploratory: test already used; midterm rules re-run on the official split; no Jev",
              "dev_runs": len(dev["y"]), "test_runs": len(y), "test_positives": int(y.sum()),
              "dev_grid": [{k: v for k, v in r.items() if k != "order"} for r in grid],
              "selected": {"feature": best["feature"], "k": best["k"], "dev_f1": best["f1"]}, "rows": {}}
    print(f"\ntest: {len(y)} runs, {int(y.sum())} looping")
    print(f"{'method':<50}{'P':>6}{'R':>6}{'F1':>6}{'F1 95%':>14}{'AUROC':>7}{'dev F1':>8}")
    for n, (p, s) in r_test.items():
        f = prf(p, y)
        row = {**f, "f1_95": interval(boot[n]["f1"]), "auroc": _auroc(s, y),
               "auroc_95": interval([b for b in boot[n]["auroc"] if b is not None]),
               "dev_f1": prf(r_dev[n][0], dev["y"])["f1"], "dev_auroc": _auroc(r_dev[n][1], dev["y"]), "vs": {}}
        for ref in refs:
            if ref == n:
                continue
            da = [a - b for a, b in zip(boot[n]["auroc"], boot[ref]["auroc"]) if a is not None and b is not None]
            df = [a - b for a, b in zip(boot[n]["f1"], boot[ref]["f1"])]
            row["vs"][ref] = {"auroc": row["auroc"] - _auroc(r_test[ref][1], y), "auroc_95": interval(da),
                              "f1": f["f1"] - prf(r_test[ref][0], y)["f1"], "f1_95": interval(df)}
        result["rows"][n] = row
        print(f"{n:<50}{100 * f['precision']:>6.1f}{100 * f['recall']:>6.1f}{100 * f['f1']:>6.1f}"
              f"  [{100 * row['f1_95'][0]:.1f},{100 * row['f1_95'][1]:.1f}]{row['auroc']:>7.3f}{100 * row['dev_f1']:>8.1f}")
    print("\npaired differences on test (row minus reference), 95% task bootstrap:")
    for n, row in result["rows"].items():
        if not n.startswith("midterm"):
            continue
        for ref, v in row["vs"].items():
            print(f"  {n[:44]:<44} vs {ref[:30]:<30} AUROC {v['auroc']:+.3f} [{v['auroc_95'][0]:+.3f},{v['auroc_95'][1]:+.3f}]"
                  f"  F1 {100 * v['f1']:+.1f} [{100 * v['f1_95'][0]:+.1f},{100 * v['f1_95'][1]:+.1f}]")
    (OUT / "midterm_loop.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {OUT / 'midterm_loop.json'}")


if __name__ == "__main__":
    main()
