from __future__ import annotations

import json
import random

import numpy as np

from verifier.data import CHANGE_FEATURES, OTHER_FEATURES, ROOT
from verifier.metrics import best_threshold, prf, task_group
from verifier.questions import CHECKLIST
from verifier.records import CHANGE_ARMS
from verifier.runner import worst_change

CASCADE_FRACTIONS = (0.0, 0.1, 0.2, 0.3, 0.5, 1.0)
N_FOLDS = 5


def dev_folds(keys: list[tuple], seed: int | None = None) -> np.ndarray:
    """Cross-validation fold of each dev run. All runs of one task share a fold."""
    tasks = [task_group(k) for k in keys]
    if seed is None:
        # The saved folds (data/dev_folds.json) are frozen and keyed by task_group, so the two ids of a
        # VisualWebArena twin share a fold. data/dev_folds_v1.json is the earlier split by raw task id,
        # which put 8 twin tasks in two folds; it is kept only as a record.
        saved = json.loads((ROOT / "data" / "dev_folds.json").read_text())
        return np.array([saved[t] for t in tasks])
    unique = sorted(set(tasks))
    random.Random(seed).shuffle(unique)
    fold_of = {t: i % N_FOLDS for i, t in enumerate(unique)}
    return np.array([fold_of[t] for t in tasks])


def variant(arm="record", checks=True, side=True, features=True, rules=True, second=True, fitted=True) -> dict:
    return dict(arm=arm, checks=checks, side=side, features=features, rules=rules, second=second, fitted=fitted)


VARIANTS = {
    "Ours (full)": variant(),
    "- record (raw input)": variant(arm="raw"),
    "- change list": variant(arm="record_nochanges", features=False),
    "- page content": variant(arm="record_nopages"),
    "- checklist questions": variant(checks=False),
    "- side-effect questions": variant(side=False),
    "- rule features": variant(features=False, rules=False),
    "- second judge": variant(second=False),
    "- fitted combiner (average)": variant(fitted=False),
}


def main_score(spec: dict, k: tuple, data: dict) -> float:
    """With any extra question on, the overall score comes from the same single request."""
    if spec["checks"] or spec["side"]:
        return data["full"][spec["arm"]][k]["success"]
    return data["jev"]["record" if spec["arm"] != "raw" else "raw"][k]


def matrix(spec: dict, keys: list[tuple], data: dict, features: dict) -> np.ndarray:
    arm = spec["arm"]
    rows = []
    for k in keys:
        row = [main_score(spec, k, data)]
        if spec["checks"]:
            row += [data["full"][arm][k][n] for n in CHECKLIST]
        if spec["side"]:
            row.append(data["full"][arm][k]["side_effect"])
            if arm in CHANGE_ARMS:
                row.append(worst_change(data["full"][arm][k]))
        if spec["features"]:
            row += [features[k][n] for n in CHANGE_FEATURES]
        if spec["rules"]:
            row += [features[k][n] for n in OTHER_FEATURES]
        rows.append(row)
    return np.array(rows, dtype=float)


def average_score(spec: dict, keys: list[tuple], data: dict) -> np.ndarray:
    arm = spec["arm"]
    return np.array([(main_score(spec, k, data) + np.mean([data["full"][arm][k][n] for n in CHECKLIST])) / 2 for k in keys])


def fit_logistic(x: np.ndarray, y: np.ndarray, folds: np.ndarray) -> tuple[dict, np.ndarray]:
    """L2 logistic regression. Returns the weights and out-of-fold dev scores.

    Features are standardized with the training rows of each fold only, so a held-out fold never shapes its own
    scaling (reliability audit M2); the final model is scaled and fitted on all dev rows after C is chosen."""
    from sklearn.linear_model import LogisticRegression

    scale = lambda rows: (x[rows].mean(0), x[rows].std(0) + 1e-9)
    best = None
    for c in (0.01, 0.1, 1.0):
        oof = np.zeros(len(y))
        for fold in np.unique(folds):
            train, held = np.where(folds != fold)[0], np.where(folds == fold)[0]
            m, s = scale(train)
            oof[held] = LogisticRegression(C=c, max_iter=5000).fit((x[train] - m) / s, y[train]).predict_proba((x[held] - m) / s)[:, 1]
        clipped = np.clip(oof, 1e-6, 1 - 1e-6)
        loss = -np.mean(y * np.log(clipped) + (1 - y) * np.log(1 - clipped))
        if best is None or loss < best[0]:
            best = (loss, c, oof)
    mean, std = scale(np.arange(len(y)))
    model = LogisticRegression(C=best[1], max_iter=5000).fit((x - mean) / std, y)
    weights = {"mean": mean.tolist(), "std": std.tolist(), "coef": model.coef_[0].tolist(),
               "intercept": float(model.intercept_[0]), "C": best[1]}
    return weights, best[2]


def apply_logistic(w: dict, x: np.ndarray) -> np.ndarray:
    z = (x - np.array(w["mean"])) / np.array(w["std"])
    return 1 / (1 + np.exp(-(z @ np.array(w["coef"]) + w["intercept"])))


def cascade(s1: np.ndarray, llm: np.ndarray, centre: float, width: float) -> tuple[np.ndarray, np.ndarray]:
    """Ask the second judge only when the first score is close to its threshold; average the two."""
    escalate = np.abs(s1 - centre) <= width
    return np.where(escalate, (s1 + llm) / 2, s1), escalate


def second_scores(spec: dict, keys: list[tuple], data: dict) -> np.ndarray:
    # Qwen was only run on the raw input and the full record, so the "- change list" and "- page content" variants
    # remove the part from Jev's input only; escalated runs still give Qwen the full record (reliability audit H2).
    return np.array([data["llm"]["raw" if spec["arm"] == "raw" else "record"][k] for k in keys])


def fit_variant(spec: dict, keys: list[tuple], y: np.ndarray, data: dict, features: dict, folds: np.ndarray) -> dict:
    out: dict = {}
    if spec["fitted"]:
        out["weights"], s1 = fit_logistic(matrix(spec, keys, data, features), y, folds)
    else:
        s1 = average_score(spec, keys, data)
    centre = best_threshold(s1, y)
    llm = second_scores(spec, keys, data)
    options = []
    for fraction in (CASCADE_FRACTIONS if spec["second"] else (0.0,)):
        width = float(np.quantile(np.abs(s1 - centre), fraction)) if fraction else -1.0
        final, _ = cascade(s1, llm, centre, width)
        threshold = best_threshold(final, y)
        options.append({"fraction": fraction, "width": width, "threshold": threshold, "dev_f1": prf(final >= threshold, y)["f1"]})
    top = max(o["dev_f1"] for o in options)
    chosen = next(o for o in options if o["dev_f1"] >= top - 0.01)  # the cheapest option that is nearly best
    return {**out, "centre": centre, **chosen}


def score_variant(spec: dict, fitted: dict, keys: list[tuple], data: dict, features: dict) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    s1 = apply_logistic(fitted["weights"], matrix(spec, keys, data, features)) if spec["fitted"] else average_score(spec, keys, data)
    final, escalated = cascade(s1, second_scores(spec, keys, data), fitted["centre"], fitted["width"])
    return final, final >= fitted["threshold"], escalated
