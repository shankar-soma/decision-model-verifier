from __future__ import annotations

import random

import numpy as np
from scipy.stats import beta, rankdata

def prf(pred: np.ndarray, y: np.ndarray) -> dict:
    tp, pp, pos = float((pred & (y == 1)).sum()), float(pred.sum()), float((y == 1).sum())
    p, r = tp / pp if pp else 0.0, tp / pos if pos else 0.0
    return {"precision": p, "recall": r, "f1": 2 * p * r / (p + r) if p + r else 0.0,
            "accuracy": float((pred == (y == 1)).mean()), "accepted": int(pp)}


def best_threshold(p: np.ndarray, y: np.ndarray) -> float:
    """Highest F1 on dev; the cut sits halfway to the next lower score."""
    values = np.unique(p)
    cuts = [(a + b) / 2 for a, b in zip(values[:-1], values[1:])] + [float(values[0]) - 1e-9]
    return float(max(cuts, key=lambda t: (prf(p >= t, y)["f1"], t)))


def auroc(items: list[tuple[float, int]]) -> float | None:
    """Chance that a random positive scores above a random negative (ties count half)."""
    scores = np.array([s for s, _ in items], dtype=float)
    y = np.array([bool(v) for _, v in items])
    positives, negatives = int(y.sum()), int((~y).sum())
    if not positives or not negatives:
        return None
    return float((rankdata(scores)[y].sum() - positives * (positives + 1) / 2) / (positives * negatives))


def task_group(key) -> str:
    """Task identity for resampling and folds. A run key (benchmark, task_id, agent) or a "benchmark|task_id" string.
    VisualWebArena serves 100 tasks under two ids, N and resized.N, with the same goal; they are one task here."""
    bench, task = (key.split("|")[:2] if isinstance(key, str) else key[:2])
    return f"{bench}|{task.replace('.resized.', '.')}"


def task_samples(keys: list[tuple], n: int = 2000, seed: int = 0) -> list[np.ndarray]:
    """Bootstrap index sets that resample whole tasks, so the agents on one task stay together."""
    groups: dict[str, list] = {}
    for i, k in enumerate(keys):
        groups.setdefault(task_group(k), []).append(i)
    members, rng = list(groups.values()), random.Random(seed)
    return [np.array([i for c in rng.choices(members, k=len(members)) for i in c]) for _ in range(n)]


def interval(values) -> list[float]:
    return [float(v) for v in np.percentile(values, [2.5, 97.5])]


def upper_bound(errors: int, n: int, delta: float = 0.05) -> float:
    """One-sided Clopper-Pearson upper limit on the error rate. The beta quantile is exact and does not overflow at large n
    (the earlier sum of binomial terms raised OverflowError at 811 of 1,106; values agree to 1e-14 where both run)."""
    if n == 0 or errors >= n:
        return 1.0
    return float(beta.ppf(1 - delta, errors + 1, n - errors))


def min_accepts(target: float, errors: int = 0, delta: float = 0.05) -> int:
    n = errors + 1
    while upper_bound(errors, n, delta) > target:
        n += 1
    return n


def curve(items: list[tuple[float, int]], delta: float = 0.05) -> list[dict]:
    """One row per distinct score used as the accept threshold. items = (score, is_success)."""
    rows = []
    for t in sorted({s for s, _ in items}, reverse=True):
        kept = [y for s, y in items if s >= t]
        false = len(kept) - sum(kept)
        rows.append({"threshold": t, "accepted": len(kept), "false_accepts": false,
                     "fasr": false / len(kept), "fasr_upper": upper_bound(false, len(kept), delta)})
    return rows


def select_threshold(items: list[tuple[float, int]], target: float, delta: float = 0.05) -> dict | None:
    """Loosest threshold certified at the target, or None if nothing can be certified."""
    start = min_accepts(target, 0, delta)
    chosen = None
    for row in curve(items, delta):
        if row["accepted"] < start:
            continue
        if row["fasr_upper"] > target:
            break
        chosen = row
    return chosen


def apply_threshold(items: list[tuple[float, int]], threshold: float) -> dict:
    kept = [y for s, y in items if s >= threshold]
    false = len(kept) - sum(kept)
    successes = sum(y for _, y in items)
    return {"n": len(items), "accepted": len(kept), "false_accepts": false,
            "fasr": false / len(kept) if kept else None,
            "success_recall": sum(kept) / successes if successes else None,
            "review_rate": 1 - len(kept) / len(items) if items else None}
