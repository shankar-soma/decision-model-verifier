"""Exploratory, free (no Jev, no new embeddings): the embedding 'revisits' signal vs the frozen looping score on test.
Test was already used, so these numbers are exploratory. Fixed before results (2026-12-05):
  scores   revisits alone; frozen loop variant (graph, 'wording 1 only'); MAIN detectors + Jev;
           frozen + revisits as mean percentile (percentiles against the dev values, as the frozen success mixes do).
  cut-offs F1 cut-off of every score chosen on dev (all dev runs with a looping label), applied once to test.
  stats    AUROC, F1 at the dev cut-off, task-bootstrap paired 95% intervals vs the frozen variant.
Revisits uses the cached page embeddings (outputs/graph/page_embeddings.jsonl); it exits if any page is missing.

Usage: python -m verifier.graph.revisits_eval [--bootstrap 2000]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

import numpy as np

from verifier.graph import score as S
from verifier.graph.embed import Embedder
from verifier.graph.embed_eval import CACHE, page_text, signals
from verifier.graph.requirements import task_text
from verifier.graph.stage import _auroc, _variants
from verifier.metrics import best_threshold, interval, prf, task_samples

OUT = Path("outputs/graph")
FROZEN = "  wording 1 only"
MAIN = "MAIN detectors + Jev (whole-run question if nothing flagged)"


def revisits(split: str, names: list[str], embedder: Embedder) -> np.ndarray:
    graphs = {}
    for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8"):
        g = json.loads(line)
        graphs[g["key"]] = g
    out = []
    for n in names:
        g = graphs[n]
        texts = [task_text(g["goal"])] + [page_text(s) for s in g["states"]]
        answer = (g["answer"] or "").strip()
        if answer:
            texts.append(answer[:16000])
        missing = [t for t in texts if embedder._ident(t) not in embedder.cache]
        if missing:
            sys.exit(f"{n}: {len(missing)} texts not in the embedding cache (this check must not spend)")
        out.append(signals(g, embedder.vectors(texts))["revisits"])
    return np.array(out, dtype=float)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--bootstrap", type=int, default=2000)
    args = ap.parse_args()
    ns = argparse.Namespace(out=OUT)
    embedder = Embedder(CACHE)
    data = {}
    for split in ("dev", "test"):
        ref = data["dev"]["base"] if split == "test" else None  # as in phase 6: dev inputs are the percentile reference
        keys, names, y, labels, base, _ = _variants(ns, split, ref)
        has = y["loop"] >= 0
        loop = {k: np.asarray(v)[has] for k, v in labels["loop"].items()}
        names = [n for n, h in zip(names, has) if h]
        data[split] = {"keys": [k for k, h in zip(keys, has) if h], "y": y["loop"][has], "base": base,
                       "frozen": loop[FROZEN], "main": loop[MAIN], "revisits": revisits(split, names, embedder)}
    dev, test = data["dev"], data["test"]

    def scores(d: dict) -> dict[str, np.ndarray]:
        mix = (S.percentiles(d["frozen"], dev["frozen"]) + S.percentiles(d["revisits"], dev["revisits"])) / 2
        return {"FROZEN: graph loop, wording 1 only": d["frozen"], "MAIN detectors + Jev": d["main"],
                "revisits (embeddings, no Jev)": d["revisits"], "frozen + revisits (mean percentile)": mix}

    s_dev, s_test, y = scores(dev), scores(test), test["y"]
    base = "FROZEN: graph loop, wording 1 only"
    samples = task_samples(test["keys"], args.bootstrap)
    boots = {n: [_auroc(s[i], y[i]) for i in samples] for n, s in s_test.items()}
    result = {"note": "exploratory: test already used; cut-offs from dev; no Jev, no new embeddings",
              "dev_runs": len(dev["y"]), "test_runs": len(y), "test_positives": int(y.sum()), "variants": {}}
    print(f"test: {len(y)} runs, {int(y.sum())} looping; cut-offs from dev ({len(dev['y'])} runs)")
    print(f"{'score':<40}{'dev AUROC':>10}{'test AUROC':>11}{'95%':>16}{'vs frozen [95%]':>26}{'F1':>7}{'P':>7}{'R':>7}")
    for n, s in s_test.items():
        cut = best_threshold(s_dev[n], dev["y"])
        f = prf(s >= cut, y)
        row = {"dev_auroc": _auroc(s_dev[n], dev["y"]), "auroc": _auroc(s, y),
               "auroc_95": interval([b for b in boots[n] if b is not None]), "dev_cutoff": float(cut), **f}
        cmp = ""
        if n != base:
            d = [a - b for a, b in zip(boots[n], boots[base]) if a is not None and b is not None]
            row["vs_frozen"], row["vs_frozen_95"] = row["auroc"] - _auroc(s_test[base], y), interval(d)
            fd = []
            cut_b = best_threshold(s_dev[base], dev["y"])
            for i in samples:
                fd.append(prf(s[i] >= cut, y[i])["f1"] - prf(s_test[base][i] >= cut_b, y[i])["f1"])
            row["f1_vs_frozen_95"] = interval(fd)
            cmp = f"{row['vs_frozen']:+.3f} [{row['vs_frozen_95'][0]:+.3f},{row['vs_frozen_95'][1]:+.3f}]"
        result["variants"][n] = row
        print(f"{n:<40}{row['dev_auroc']:>10.3f}{row['auroc']:>11.3f}  [{row['auroc_95'][0]:.3f},{row['auroc_95'][1]:.3f}]"
              f"{cmp:>26}{100 * f['f1']:>7.1f}{100 * f['precision']:>7.1f}{100 * f['recall']:>7.1f}")
    for n, row in result["variants"].items():
        if "f1_vs_frozen_95" in row:
            print(f"  F1 difference vs frozen, 95%: {n}: [{100 * row['f1_vs_frozen_95'][0]:+.1f}, {100 * row['f1_vs_frozen_95'][1]:+.1f}]")
    (OUT / "revisits_eval.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    print(f"wrote {OUT / 'revisits_eval.json'}")


if __name__ == "__main__":
    main()
