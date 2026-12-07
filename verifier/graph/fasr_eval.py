"""Exploratory, free (saved scores only; no Jev, no OpenAI): answers three reviewer questions on success.
Test was already used, so the test numbers here are exploratory (a further use of test). Fixed before results (2026-12-05):
  methods   Jev on the record, Jev on the truncated raw input, Qwen on the truncated raw input (saved Stage 1 answers,
            chosen prompt), and the graph's success variants (saved phase 4 answers; frozen = per-requirement min).
  (1) FASR at a fixed review rate: test FASR among the top 10/20/25% of runs by score (ties shared in proportion,
      as in followup.py), so every method accepts the same number of runs.
  (2) Certification: Learn-then-Test fixed-sequence selection on dev at 10/20/30% (metrics.select_threshold, one-sided
      95% Clopper-Pearson), then the dev threshold applied to test.
  (3) Reachability: for every accept count n (top-n by score), the one-sided 95% Clopper-Pearson upper bound on FASR,
      on dev and test, next to the bound with zero errors (the best any method could do at n).
  (4) Same success question, three inputs: Jev on raw vs record vs graph rendering (whole-run question, wording 1),
      AUROC with paired task-bootstrap 95% intervals (VisualWebArena twins grouped), F1 at the dev F1 cut.

Usage: python -m verifier.graph.fasr_eval [--bootstrap 2000]
Writes outputs/graph/fasr_eval.json. The figure is drawn by paper/icml/figs/fasr_reach.py.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from verifier.data import ROOT, read_jsonl
from verifier.graph.stage import _auroc, _variants
from scipy.stats import beta

from verifier.metrics import apply_threshold, best_threshold, interval, min_accepts, prf, select_threshold, task_samples

OUT = Path("outputs/graph")
PROMPT = "neutral_reasoned"  # chosen prompt for both Jev and Qwen (results/main/prompt_*.json)
GRAPH = {"Graph, per-requirement min (frozen)": "graph, per-requirement min",
         "Graph, per-requirement mean": "graph, per-requirement mean",
         "Graph, whole-run, wording 1": "graph, whole-run, wording 1 only"}


def stage1_scores() -> dict[str, dict[tuple, float]]:
    for kind in ("jev", "llm"):
        chosen = json.loads((ROOT / "results" / "main" / f"prompt_{kind}.json").read_text())["chosen"]
        assert chosen == PROMPT, f"{kind} prompt is {chosen}"
    ids = {}
    for r in read_jsonl(ROOT / "results" / "main" / "runs.jsonl"):
        for name in ("jev|record|main", "jev|raw|main", "llm|raw|main"):
            ids[r["ids"][f"{name}|{PROMPT}"]] = (name, tuple(r["key"]))
    out = {"jev|record|main": {}, "jev|raw|main": {}, "llm|raw|main": {}}
    for kind in ("jev", "llm"):
        for r in read_jsonl(ROOT / "results" / "main" / f"{kind}_responses.jsonl"):
            if r["id"] in ids:
                name, key = ids[r["id"]]
                out[name][key] = float(r["values"]["success"])
    return out


def upper_bound(errors: int, n: int, delta: float = 0.05) -> float:
    """One-sided Clopper-Pearson upper limit (same as metrics.upper_bound, without its large-n overflow)."""
    return 1.0 if errors >= n else float(beta.ppf(1 - delta, errors + 1, n - errors))


def curve(items):
    """Top-n by score at every distinct threshold: (accepted, false accepts, upper bound)."""
    s = np.array([a for a, _ in items]); y = np.array([b for _, b in items])
    out = []
    for t in sorted(set(s.tolist()), reverse=True):
        kept = y[s >= t]
        false = int(len(kept) - kept.sum())
        out.append({"accepted": int(len(kept)), "false_accepts": false, "fasr_upper": upper_bound(false, len(kept))})
    return out


def fasr_at(s: np.ndarray, y: np.ndarray, share: float) -> float:
    """FASR among the highest-scoring share; runs tied at the cut count in proportion (as in followup.py)."""
    want = int(round(share * len(s)))
    cut = np.sort(s)[::-1][want - 1]
    above, tied = s > cut, s == cut
    good = y[above].sum() + (want - above.sum()) * y[tied].mean()
    return float(1 - good / want)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    ns = argparse.Namespace(out=OUT)
    s1 = stage1_scores()
    data = {}
    for split in ("dev", "test"):
        ref = data["dev"]["base"] if split == "test" else None
        keys, _, y, labels, base, _ = _variants(ns, split, ref)
        has = y["success"] >= 0
        keys = [tuple(k) for k, h in zip(keys, has) if h]
        succ = {n: np.asarray(v)[has] for n, v in labels["success"].items()}
        scores = {"Jev, short record": np.array([s1["jev|record|main"][k] for k in keys]),
                  "Jev, truncated raw input": np.array([s1["jev|raw|main"][k] for k in keys]),
                  "Qwen, truncated raw input": np.array([s1["llm|raw|main"][k] for k in keys])}
        assert np.allclose(scores["Jev, short record"], succ["BASELINE record, whole-run (report)"]), "record scores differ"
        scores.update({name: succ[v] for name, v in GRAPH.items()})
        data[split] = {"keys": keys, "y": y["success"][has].astype(int), "base": base, "scores": scores}
        print(f"{split}: {len(keys)} runs, {int(data[split]['y'].sum())} successes")
    dev, test = data["dev"], data["test"]
    names = list(test["scores"])
    result = {"note": "exploratory: test already used; saved scores only; no model calls",
              "runs": {s: len(data[s]["y"]) for s in data}, "successes": {s: int(data[s]["y"].sum()) for s in data}}

    # (1) fixed review rate
    shares = (0.10, 0.20, 0.25)
    result["top_share_fasr"] = {n: {str(sh): fasr_at(test["scores"][n], test["y"], sh) for sh in shares} for n in names}
    print("\n(1) test FASR among the top share of runs")
    print(f"{'':36s}" + "".join(f"{'top ' + format(sh, '.0%'):>10s}" for sh in shares))
    for n in names:
        print(f"{n:36s}" + "".join(f"{100 * result['top_share_fasr'][n][str(sh)]:10.1f}" for sh in shares))

    # (1b) paired task-bootstrap intervals: graph variants minus the record, at each share
    boot_samples = task_samples([list(k) for k in test["keys"]], args.bootstrap)
    ref = "Jev, short record"
    result["top_share_diff"] = {}
    for n in names:
        if n == ref:
            continue
        result["top_share_diff"][n] = {}
        for sh in shares:
            d = [fasr_at(test["scores"][n][i], test["y"][i], sh) - fasr_at(test["scores"][ref][i], test["y"][i], sh)
                 for i in boot_samples]
            est = result["top_share_fasr"][n][str(sh)] - result["top_share_fasr"][ref][str(sh)]
            result["top_share_diff"][n][str(sh)] = {"diff": est, "ci95": interval(d)}
        print(f"  {n:34s} minus record: " + "  ".join(
            f"{100 * v['diff']:+.1f} [{100 * v['ci95'][0]:+.1f},{100 * v['ci95'][1]:+.1f}]" for v in result["top_share_diff"][n].values()))

    # (2) certification on dev, applied to test
    result["certified"] = {}
    print("\n(2) certified on dev (one-sided 95%), applied to test")
    for n in names:
        for target in (0.10, 0.20, 0.30):
            found = select_threshold(list(zip(dev["scores"][n].tolist(), dev["y"].tolist())), target)
            row = {"dev": found}
            if found:
                t = apply_threshold(list(zip(test["scores"][n].tolist(), test["y"].tolist())), found["threshold"])
                row["test"] = t
                row["test_upper"] = upper_bound(t["false_accepts"], t["accepted"]) if t["accepted"] else None
            result["certified"][f"{n} @ {target}"] = row
            print(f"  {n:36s} {target:.0%}: " + ("nothing certified on dev" if not found else
                  f"dev {found['accepted']} accepts / {found['false_accepts']} wrong; test {row['test']['accepted']} accepts, "
                  f"{row['test']['false_accepts']} wrong, FASR {100 * (row['test']['fasr'] or 0):.1f}%"))

    # (3) reachability: best upper bound over accept counts
    result["reach"] = {}
    print("\n(3) lowest one-sided 95% upper bound on FASR over all accept counts (accepts at that point)")
    for split in ("dev", "test"):
        d = data[split]
        result["reach"][split] = {}
        for n in names:
            rows = curve(list(zip(d["scores"][n].tolist(), d["y"].tolist())))
            best = min(rows, key=lambda r: r["fasr_upper"])
            result["reach"][split][n] = {"curve": [(r["accepted"], r["false_accepts"], r["fasr_upper"]) for r in rows],
                                         "best_upper": best["fasr_upper"], "best_accepts": best["accepted"],
                                         "best_false": best["false_accepts"]}
            print(f"  {split:4s} {n:36s} {100 * best['fasr_upper']:5.1f}% at {best['accepted']} accepts ({best['false_accepts']} wrong)")
    result["zero_error_min_accepts"] = {str(t): min_accepts(t) for t in (0.10, 0.20, 0.30)}
    print("  accepts needed with zero errors:", result["zero_error_min_accepts"])

    # (4) same question, three inputs
    y, keys = test["y"], test["keys"]
    samples = task_samples([list(k) for k in keys], args.bootstrap)
    three = {"raw": ("Jev, truncated raw input", None), "record": ("Jev, short record", None),
             "graph": ("Graph, whole-run, wording 1", None)}
    boot = {}
    result["three_inputs"] = {}
    for short, (n, _) in three.items():
        s, cut = test["scores"][n], best_threshold(dev["scores"][n], dev["y"])
        boot[short] = [_auroc(s[i], y[i]) for i in samples]
        m = prf(s >= cut, y)
        result["three_inputs"][short] = {"method": n, "auroc": _auroc(s, y), "auroc_95": interval(boot[short]),
                                         "f1": m["f1"], "precision": m["precision"], "recall": m["recall"], "dev_cut": cut}
    for a, b in (("graph", "raw"), ("record", "raw"), ("graph", "record")):
        d = result["three_inputs"][a]["auroc"] - result["three_inputs"][b]["auroc"]
        result["three_inputs"][f"{a} minus {b}"] = {"auroc": d, "auroc_95": interval([p - q for p, q in zip(boot[a], boot[b])])}
    wanted = set(keys)
    last = {tuple(r["key"]): r["usage"]["input_tokens"] for r in read_jsonl(OUT / "jev_responses.jsonl")
            if r["arm"] == "graph" and r["qset"] == "ask_w0_p0" and tuple(r["key"]) in wanted}  # one request per run
    tokens = list(last.values())
    result["three_inputs"]["graph_tokens_mean"] = float(np.mean(tokens)) if tokens else None
    result["three_inputs"]["graph_tokens_median"] = float(np.median(tokens)) if tokens else None
    result["three_inputs"]["graph_tokens_runs"] = len(tokens)
    print("\n(4) same success question on three inputs (test)")
    for short in three:
        r = result["three_inputs"][short]
        print(f"  {short:7s} AUROC {r['auroc']:.3f} [{r['auroc_95'][0]:.3f},{r['auroc_95'][1]:.3f}]  F1 {100 * r['f1']:.1f}"
              f"  P {100 * r['precision']:.1f}  R {100 * r['recall']:.1f}")
    for k in ("graph minus raw", "record minus raw", "graph minus record"):
        r = result["three_inputs"][k]
        print(f"  {k:20s} {r['auroc']:+.3f} [{r['auroc_95'][0]:+.3f},{r['auroc_95'][1]:+.3f}]")
    print(f"  graph request input tokens, mean over {len(tokens)} test runs: {result['three_inputs']['graph_tokens_mean']}")

    (OUT / "fasr_eval.json").write_text(json.dumps(result, indent=1, default=float), encoding="utf-8")
    print(f"\nwrote {OUT / 'fasr_eval.json'}")


if __name__ == "__main__":
    main()
