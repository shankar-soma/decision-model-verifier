"""Independent re-implementation of the headline numbers (methods review, round 1).

Written by the auditor. Does NOT import anything from `verifier/`. Uses pandas for labels and
scikit-learn for AUROC / thresholds, so it is a check on the authors' own metric code
(verifier/metrics.py) and label loader (verifier/data.py).

R was not available on the audit machine, so the cross-language audit is replaced by a
cross-implementation audit in Python with different libraries and code paths.

Usage (from the repository root):
    python code/replication/replicate_headline.py
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score

ROOT = Path(__file__).resolve().parents[2]
PROMPT = "neutral_reasoned"


# ---------------------------------------------------------------- labels
def labels(split: str, column: str) -> pd.Series:
    ann = pd.read_csv(ROOT / "data" / "annotations.csv", encoding="utf-8-sig")
    spl = pd.read_csv(ROOT / "data" / "official_splits.csv", encoding="utf-8-sig")
    primary = ann.drop_duplicates(["benchmark", "task_id", "model_name"], keep="first").copy()
    primary["base_id"] = primary["task_id"].str.replace(".resized", "", regex=False).str.replace(".improved", "", regex=False)
    primary = primary.merge(spl[["task_id", "split"]].rename(columns={"task_id": "base_id"}), on="base_id", how="left",
                            validate="many_to_one")
    assert primary["split"].notna().all(), "run with no split"
    primary = primary[primary["split"] == split]
    pos, neg = {"trajectory_success": ("Successful", "Unsuccessful"),
                "trajectory_side_effect": ("Yes", "No"), "trajectory_looping": ("Yes", "No")}[column]
    keep = primary[primary[column].isin([pos, neg])]
    if column != "trajectory_success":  # authors' rule: only runs that also have a success label
        succ = set(labels(split, "trajectory_success").index)
        keep = keep[[k in succ for k in zip(keep.benchmark, keep.task_id, keep.model_name)]]
    return pd.Series((keep[column] == pos).astype(int).values,
                     index=pd.MultiIndex.from_frame(keep[["benchmark", "task_id", "model_name"]]))


def task_of(key) -> str:
    return f"{key[0]}|{key[1].replace('.resized.', '.')}"


# ---------------------------------------------------------------- saved Stage 1 scores
def stage1() -> dict[str, dict[tuple, dict]]:
    ids = {}
    for line in (ROOT / "results" / "main" / "runs.jsonl").read_text(encoding="utf-8").splitlines():
        r = json.loads(line)
        for name in ("jev|record|main", "jev|raw|main", "llm|raw|main", "llm|record|main", "jev|record|full"):
            ident = r["ids"].get(f"{name}|{PROMPT}")
            if ident:
                ids[ident] = (name, tuple(r["key"]))
    out: dict[str, dict] = {n: {} for n in ("jev|record|main", "jev|raw|main", "llm|raw|main", "llm|record|main", "jev|record|full")}
    for kind in ("jev", "llm"):
        for line in (ROOT / "results" / "main" / f"{kind}_responses.jsonl").read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            r = json.loads(line)
            if r["id"] in ids:
                name, key = ids[r["id"]]
                out[name][key] = r["values"]
    return out


def f1_cut(scores: np.ndarray, y: np.ndarray) -> float:
    """Independent threshold rule: try every observed score as '>= cut'; highest F1, ties -> highest cut."""
    best = (-1.0, None)
    for c in np.unique(scores):
        f = f1_score(y, scores >= c, zero_division=0)
        if f > best[0] or (f == best[0] and c > best[1]):
            best = (f, c)
    return float(best[1])


def evaluate(name, dev_s, dev_y, te_s, te_y, authors_cut=None):
    cut = f1_cut(dev_s, dev_y)
    row = {"method": name, "my_cut": cut, "auroc": roc_auc_score(te_y, te_s)}
    for tag, c in (("mine", cut), ("authors", authors_cut)):
        if c is None:
            continue
        pred = te_s >= c
        row[f"P_{tag}"] = 100 * precision_score(te_y, pred, zero_division=0)
        row[f"R_{tag}"] = 100 * recall_score(te_y, pred, zero_division=0)
        row[f"F1_{tag}"] = 100 * f1_score(te_y, pred, zero_division=0)
    return row


def boot_f1(te_keys, te_s, te_y, cut, n=2000, seed=12345):
    """Task-clustered bootstrap of F1, own RNG and own grouping."""
    groups = pd.Series(range(len(te_keys))).groupby([task_of(k) for k in te_keys]).apply(list).tolist()
    rng = np.random.default_rng(seed)
    vals = []
    for _ in range(n):
        idx = np.concatenate([groups[i] for i in rng.integers(0, len(groups), len(groups))])
        vals.append(100 * f1_score(te_y[idx], te_s[idx] >= cut, zero_division=0))
    return np.percentile(vals, [2.5, 97.5])


def main():
    cfg = json.loads((ROOT / "results" / "main" / "config.json").read_text())
    s = stage1()
    rows = []
    dev, test = labels("dev", "trajectory_success"), labels("test", "trajectory_success")
    print(f"success labels: dev {len(dev)} runs / {dev.sum()} pos ; test {len(test)} runs / {test.sum()} pos")
    for name, src, ck in (("Jev, record", "jev|record|main", "Jev, record"), ("Jev, raw", "jev|raw|main", "Jev, raw"),
                          ("Qwen, raw", "llm|raw|main", "LLM judge, raw (baseline)"),
                          ("Qwen, record", "llm|record|main", "LLM judge, record")):
        ds = np.array([s[src][k]["success"] for k in dev.index]); ts = np.array([s[src][k]["success"] for k in test.index])
        rows.append(evaluate(name, ds, dev.values, ts, test.values, cfg["baselines"][ck]["threshold"]))
        if name == "Jev, record":
            lo, hi = boot_f1(list(test.index), ts, test.values, cfg["baselines"][ck]["threshold"])
            rows[-1]["F1_ci_mine"] = f"[{lo:.1f}, {hi:.1f}]"

    # Side effects, per change (max over change_n) and whole-run, on the record
    sd, st = labels("dev", "trajectory_side_effect"), labels("test", "trajectory_side_effect")
    print(f"side labels: dev {len(sd)} / {sd.sum()} pos ; test {len(st)} / {st.sum()} pos")
    worst = lambda v: max([p for n, p in v.items() if n.startswith("change_") and n[7:].isdigit()], default=0.0)
    for name, f, ck in (("Jev side, per change", worst, "Jev, per-change questions, record"),
                        ("Jev side, whole run (record)", lambda v: v["side_effect"], "Jev, whole-run question, record")):
        ds = np.array([f(s["jev|record|full"][k]) for k in sd.index]); ts = np.array([f(s["jev|record|full"][k]) for k in st.index])
        rows.append(evaluate(name, ds, sd.values, ts, st.values, cfg["side_thresholds"][ck]))

    # Graph stage, from saved answers (results/graph). Success and looping only (side events need graphs_*.jsonl,
    # which are not in the repository).
    ans = {sp: json.loads((ROOT / "results" / "graph" / f"answers_{sp}.json").read_text(encoding="utf-8")) for sp in ("dev", "test")}
    frozen = json.loads((ROOT / "results" / "graph" / "frozen_config.json").read_text())
    mean_w = lambda r, q: float(np.mean([w[q] for w in r["wordings"]]))
    def req(r, how):
        v = [mean_w(r, f"req_{i}") for i in range(1, len(r["requirements"]) + 1)]
        return mean_w(r, "success") if not v else (min(v) if how == "min" else float(np.mean(v)))
    def loop_w0(r):
        if r["loop_segments"]:
            return max(seg["values"][0] for seg in r["loop_segments"])
        return r["wordings"][0]["loop_run"]
    name_of = lambda k: "|".join(k)
    for name, f, col, cut in (("Graph succ, req min (frozen)", lambda r: req(r, "min"), "trajectory_success", frozen["success"]["threshold"]),
                              ("Graph succ, req mean", lambda r: req(r, "mean"), "trajectory_success", None),
                              ("Graph succ, whole w1", lambda r: r["wordings"][0]["success"], "trajectory_success", None),
                              ("Graph loop, main w1 (frozen)", loop_w0, "trajectory_looping", frozen["loop"]["threshold"])):
        dl, tl = labels("dev", col), labels("test", col)
        ds = np.array([f(ans["dev"][name_of(k)]) for k in dl.index]); ts = np.array([f(ans["test"][name_of(k)]) for k in tl.index])
        rows.append(evaluate(name, ds, dl.values, ts, tl.values, cut))

    # Looping baseline: midterm rule (repeated 3-action n-grams >= 1), from saved Stage 1 features
    feats = {tuple(json.loads(l)["key"]): json.loads(l)["features"] for l in (ROOT / "results" / "main" / "runs.jsonl").read_text(encoding="utf-8").splitlines()}
    tl = labels("test", "trajectory_looping")
    ng = np.array([np.expm1(feats[k]["repeated_ngrams"]) for k in tl.index])
    rows.append({"method": "Midterm loop rule (ngram>=1)", "auroc": roc_auc_score(tl.values, ng),
                 "F1_authors": 100 * f1_score(tl.values, ng >= 1), "P_authors": 100 * precision_score(tl.values, ng >= 1),
                 "R_authors": 100 * recall_score(tl.values, ng >= 1)})
    print(f"loop labels: test {len(tl)} / {tl.sum()} pos")

    df = pd.DataFrame(rows).set_index("method")
    pd.set_option("display.width", 250)
    print(df.round(3).to_string())
    out = ROOT / "code" / "replication" / "replication_output.csv"
    df.round(4).to_csv(out)
    print("wrote", out)


if __name__ == "__main__":
    main()
