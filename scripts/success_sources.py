"""Where the success signal comes from: record sections, no-model baselines, Jev against Qwen, agents and run length."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np
from scipy.stats import spearmanr
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier.data import official  # noqa: E402
from verifier.metrics import auroc, best_threshold, interval, prf, task_samples  # noqa: E402
from verifier.runner import Runner  # noqa: E402

FEATURES = ["changes", "no_visible_change", "error_messages", "repeated", "values_entered", "revisits",
            "max_state_visits", "repeated_ngrams", "steps", "has_answer", "says_infeasible"]


def load(split_keys: dict[str, list], out: Path) -> tuple[dict, dict]:
    config = json.loads((out / "config.json").read_text())
    runner = Runner(SimpleNamespace(out=out, cleaned=None, llm_model=config["llm_model"], offline=True, mock=False))
    return {s: runner.collect_all(k, config["prompts"]) for s, k in split_keys.items()}, runner.inputs.rows


def evaluate(dev: np.ndarray, test: np.ndarray, y_dev: np.ndarray, y_test: np.ndarray, samples) -> dict:
    cut = best_threshold(dev, y_dev)
    pred = test >= cut
    row = {"cut": cut, "auroc": auroc(list(zip(test.tolist(), y_test.tolist()))), **prf(pred, y_test)}
    row["f1_95"] = interval([prf(pred[i], y_test[i])["f1"] for i in samples])
    row["auroc_95"] = interval([auroc(list(zip(test[i].tolist(), y_test[i].tolist()))) for i in samples])
    return row


def paired(a: np.ndarray, b: np.ndarray, cut_a: float, cut_b: float, y: np.ndarray, samples) -> dict:
    f1 = lambda s, c, i: prf(s[i] >= c, y[i])["f1"]
    roc = lambda s, i: auroc(list(zip(s[i].tolist(), y[i].tolist())))
    d_f1 = [f1(a, cut_a, i) - f1(b, cut_b, i) for i in samples]
    d_roc = [roc(a, i) - roc(b, i) for i in samples]
    every = np.arange(len(y))
    return {"f1": 100 * (f1(a, cut_a, every) - f1(b, cut_b, every)), "f1_95": [100 * v for v in interval(d_f1)],
            "auroc": roc(a, every) - roc(b, every), "auroc_95": interval(d_roc)}


def diff_text(d: dict) -> str:
    return (f"F1 {d['f1']:+.1f} [{d['f1_95'][0]:+.1f}, {d['f1_95'][1]:+.1f}], "
            f"AUROC {d['auroc']:+.3f} [{d['auroc_95'][0]:+.3f}, {d['auroc_95'][1]:+.3f}]")


def main() -> None:
    labels = {s: official(s) for s in ("dev", "test")}
    keys = {s: list(v) for s, v in labels.items()}
    y = {s: np.array([labels[s][k] for k in keys[s]], dtype=int) for s in labels}
    data, rows = load(keys, ROOT / "results" / "main")
    samples = task_samples(keys["test"], 2000)

    def scores(get) -> dict[str, np.ndarray]:
        return {s: np.array([get(data[s], k) for k in keys[s]], dtype=float) for s in keys}

    systems = {
        "Jev, record": scores(lambda d, k: d["jev"]["record"][k]),
        "Jev, raw": scores(lambda d, k: d["jev"]["raw"][k]),
        "Qwen, raw": scores(lambda d, k: d["llm"]["raw"][k]),
        "Qwen, record": scores(lambda d, k: d["llm"]["record"][k]),
    }
    sections = {
        "Full record": scores(lambda d, k: d["full"]["record"][k]["success"]),
        "Record without change list": scores(lambda d, k: d["full"]["record_nochanges"][k]["success"]),
        "Record without page digests": scores(lambda d, k: d["full"]["record_nopages"][k]["success"]),
        "Raw input": scores(lambda d, k: d["full"]["raw"][k]["success"]),
    }
    feat = {s: np.array([[rows[k]["features"][f] for f in FEATURES] for k in keys[s]]) for s in keys}
    column = lambda s, name: feat[s][:, FEATURES.index(name)]
    scaler = StandardScaler().fit(feat["dev"])
    model = LogisticRegression(C=1.0, max_iter=1000).fit(scaler.transform(feat["dev"]), y["dev"])
    code_only = {s: model.predict_proba(scaler.transform(feat[s]))[:, 1] for s in keys}
    baselines = {
        "Code features only (logistic regression)": code_only,
        "Fewer steps": {s: -column(s, "steps") for s in keys},
    }

    def table(group: dict, reference: str | None) -> dict:
        out = {}
        for name, s in group.items():
            row = evaluate(s["dev"], s["test"], y["dev"], y["test"], samples)
            if reference and name != reference:
                ref = group[reference]
                row["vs_reference"] = paired(s["test"], ref["test"], row["cut"], out[reference]["cut"], y["test"], samples)
            out[name] = row
        return out

    result = {"note": "test split; thresholds maximize F1 on development data; task-bootstrap 95% intervals; saved answers only",
              "runs": int(len(y["test"])), "successes": int(y["test"].sum())}
    result["record_sections"] = table(sections, "Full record")
    result["no_model_baselines"] = table({"Jev, record": systems["Jev, record"], **baselines}, "Jev, record")
    always = prf(np.ones(len(y["test"]), dtype=bool), y["test"])
    result["no_model_baselines"]["Always yes"] = {"auroc": 0.5, **always}

    jev, qwen = systems["Jev, record"], systems["Qwen, raw"]
    cut_j, cut_q = best_threshold(jev["dev"], y["dev"]), best_threshold(qwen["dev"], y["dev"])
    right_j, right_q = (jev["test"] >= cut_j) == (y["test"] == 1), (qwen["test"] >= cut_q) == (y["test"] == 1)
    rank = lambda s, ref: np.searchsorted(np.sort(ref), s, side="right") / len(ref)
    mixed = {s: (rank(jev[s], jev["dev"]) + rank(qwen[s], qwen["dev"])) / 2 for s in keys}
    combo = evaluate(mixed["dev"], mixed["test"], y["dev"], y["test"], samples)
    combo["vs_jev"] = paired(mixed["test"], jev["test"], combo["cut"], cut_j, y["test"], samples)
    combo["vs_qwen"] = paired(mixed["test"], qwen["test"], combo["cut"], cut_q, y["test"], samples)
    result["jev_and_qwen"] = {
        "spearman": float(spearmanr(jev["test"], qwen["test"])[0]),
        "both_right": int((right_j & right_q).sum()), "only_jev_right": int((right_j & ~right_q).sum()),
        "only_qwen_right": int((~right_j & right_q).sum()), "both_wrong": int((~right_j & ~right_q).sum()),
        "mean_of_ranks": combo,
    }

    agent = np.array([k[2] for k in keys["test"]])
    steps = np.rint(np.expm1(column("test", "steps"))).astype(int)
    groups = {f"agent: {a.replace('GenericAgent-', '')}": agent == a for a in sorted(set(agent))}
    groups.update({"steps 1 to 14": steps < 15, "steps 15 to 29": (steps >= 15) & (steps < 30), "steps 30 (limit)": steps >= 30})
    result["subsets"] = {}
    judges = {"Jev, record": systems["Jev, record"], "Jev, raw": systems["Jev, raw"],
              "Qwen, record": systems["Qwen, record"], "Qwen, raw": qwen}
    cuts = {name: best_threshold(s["dev"], y["dev"]) for name, s in judges.items()}
    for name, mask in groups.items():
        row = {"runs": int(mask.sum()), "successes": int(y["test"][mask].sum())}
        for label, s in judges.items():
            row[label] = {"auroc": auroc(list(zip(s["test"][mask].tolist(), y["test"][mask].tolist()))),
                          "f1": 100 * prf(s["test"][mask] >= cuts[label], y["test"][mask])["f1"]}
        gap = []
        for i in samples:
            i = i[mask[i]]
            if y["test"][i].min() != y["test"][i].max():
                roc = lambda s: auroc(list(zip(s["test"][i].tolist(), y["test"][i].tolist())))
                gap.append(roc(jev) - roc(qwen))
        row["Jev record minus Qwen raw, AUROC"] = {"estimate": row["Jev, record"]["auroc"] - row["Qwen, raw"]["auroc"], "95": interval(gap)}
        for judge in ("Jev", "Qwen"):
            diffs = []
            for i in samples:
                i = i[mask[i]]
                if y["test"][i].min() == y["test"][i].max():
                    continue
                roc = lambda s: auroc(list(zip(s["test"][i].tolist(), y["test"][i].tolist())))
                diffs.append(roc(judges[f"{judge}, record"]) - roc(judges[f"{judge}, raw"]))
            row[f"{judge} record minus raw, AUROC"] = {"estimate": row[f"{judge}, record"]["auroc"] - row[f"{judge}, raw"]["auroc"],
                                                       "95": interval(diffs)}
        result["subsets"][name] = row

    def at_recall(p: np.ndarray, target: float) -> dict:
        order = np.argsort(-p, kind="stable")
        hit = np.cumsum(y["test"][order]) / y["test"].sum()
        n = int(np.searchsorted(hit, target) + 1)
        return {"precision": float(y["test"][order][:n].mean()), "runs_flagged": n}

    result["precision_at_recall"] = {name: {str(t): at_recall(s["test"], t) for t in (0.6, 0.7, 0.8, 0.9)}
                                     for name, s in (("Jev, record", jev), ("Jev, raw", systems["Jev, raw"]),
                                                     ("Qwen, raw", qwen), ("Qwen, record", systems["Qwen, record"]))}

    lines = [f"test: {result['runs']} runs, {result['successes']} successes; F1 and AUROC with the cut from development data"]
    for title, group in (("Record sections (Jev success question, same request)", result["record_sections"]),
                         ("Jev on the record against code-only baselines", result["no_model_baselines"])):
        lines += ["", title, f"{'':44s}{'P':>6s}{'R':>6s}{'F1':>6s}{'F1 95%':>16s}{'AUROC':>7s}  vs first row (dF1, dAUROC)"]
        for name, r in group.items():
            ci = f"[{100 * r['f1_95'][0]:.1f}, {100 * r['f1_95'][1]:.1f}]" if "f1_95" in r else ""
            d = r.get("vs_reference")
            diff = f"{d['f1']:+.1f} [{d['f1_95'][0]:+.1f}, {d['f1_95'][1]:+.1f}]  {d['auroc']:+.3f} [{d['auroc_95'][0]:+.3f}, {d['auroc_95'][1]:+.3f}]" if d else ""
            lines.append(f"{name:44s}{100 * r['precision']:6.1f}{100 * r['recall']:6.1f}{100 * r['f1']:6.1f}{ci:>16s}{r['auroc']:7.3f}  {diff}")
    j = result["jev_and_qwen"]
    lines += ["", f"Jev record and Qwen raw: Spearman {j['spearman']:.3f}; both right {j['both_right']}, only Jev {j['only_jev_right']}, "
              f"only Qwen {j['only_qwen_right']}, both wrong {j['both_wrong']}",
              f"mean of ranks: F1 {100 * combo['f1']:.1f} [{100 * combo['f1_95'][0]:.1f}, {100 * combo['f1_95'][1]:.1f}], AUROC {combo['auroc']:.3f}; "
              "vs Jev " + diff_text(combo["vs_jev"]) + "; vs Qwen " + diff_text(combo["vs_qwen"]),
              "", f"{'subset (AUROC; F1)':36s}{'runs':>6s}{'succ':>6s}" + "".join(f"{n:>17s}" for n in judges)
              + "   AUROC Jev record minus Qwen raw; record minus raw for Jev, Qwen"]
    for name, r in result["subsets"].items():
        cells = "".join(f"{r[n]['auroc']:10.3f};{r[n]['f1']:5.1f}" for n in judges)
        jd, qd = r["Jev record minus raw, AUROC"], r["Qwen record minus raw, AUROC"]
        g = r["Jev record minus Qwen raw, AUROC"]
        lines.append(f"{name:36s}{r['runs']:6d}{r['successes']:6d}{cells}   {g['estimate']:+.3f} [{g['95'][0]:+.3f}, {g['95'][1]:+.3f}]  "
                     f"{jd['estimate']:+.3f} [{jd['95'][0]:+.3f}, {jd['95'][1]:+.3f}]  {qd['estimate']:+.3f} [{qd['95'][0]:+.3f}, {qd['95'][1]:+.3f}]")
    lines += ["", "precision when the top-scored runs are taken until this share of successes is found"]
    for name, r in result["precision_at_recall"].items():
        lines.append(f"{name:16s}" + "  ".join(f"recall {t}: {100 * v['precision']:.1f} ({v['runs_flagged']} runs)" for t, v in r.items()))
    (ROOT / "results" / "success_sources.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (ROOT / "results" / "success_sources.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
