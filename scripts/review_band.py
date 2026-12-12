"""Accept / reject / review with two cut-offs on a judge's success score (exploratory: test was already used)."""
from __future__ import annotations

import json
from pathlib import Path
import sys
from types import SimpleNamespace

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier.data import official  # noqa: E402
from verifier.metrics import interval, task_samples  # noqa: E402
from verifier.runner import Runner  # noqa: E402

BAR = 0.9
JUDGES = (("Jev, record", "jev", "record"), ("Qwen, raw", "llm", "raw"))


def cutoffs(s: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    """Lowest cut-off whose accepts are >= BAR successes; highest whose rejects are >= BAR failures (inf if none)."""
    high = min((t for t in np.unique(s) if y[s >= t].mean() >= BAR), default=np.inf)
    low = max((t for t in np.unique(s) if 1 - y[s <= t].mean() >= BAR), default=-np.inf)
    assert low < high, "the accept and reject bands overlap"
    return float(low), float(high)


def rates(s: np.ndarray, y: np.ndarray, low: float, high: float) -> dict:
    acc, rej = s >= high, s <= low
    return {"accepted": float(acc.mean()), "rejected": float(rej.mean()), "review": float(1 - acc.mean() - rej.mean()),
            "accept_accuracy": float(y[acc].mean()) if acc.any() else None,
            "reject_accuracy": float(1 - y[rej].mean()) if rej.any() else None}


def main() -> None:
    out = ROOT / "results" / "main"
    config = json.loads((out / "config.json").read_text())
    runner = Runner(SimpleNamespace(out=out, cleaned=None, llm_model=config["llm_model"], offline=True, mock=False))

    def scores(split: str, kind: str, arm: str) -> tuple[list, np.ndarray, np.ndarray]:
        labels = official(split)
        keys = list(labels)
        got = runner.collect(kind, keys, arm, "main", config["prompts"][kind])
        return keys, np.array([got[k]["values"]["success"] for k in keys]), np.array([labels[k] for k in keys], dtype=float)

    result = {"note": f"exploratory; cut-offs chosen on dev at {BAR:.0%}, applied once to test", "judges": {}}
    lines = [f"{'judge, split':18s}{'accept %':>10s}{'reject %':>10s}{'review %':>10s}"
             f"{'accepts right %':>17s}{'95% CI':>15s}{'rejects right %':>17s}{'95% CI':>15s}"]
    pct = lambda v: f"{100 * v:.1f}" if v is not None else "-"
    ci = lambda c: f"[{pct(c[0])}, {pct(c[1])}]" if c else ""
    for name, kind, arm in JUDGES:
        _, ds, dy = scores("dev", kind, arm)
        keys, ts, ty = scores("test", kind, arm)
        low, high = cutoffs(ds, dy)
        row = {"low": low, "high": high, "dev": rates(ds, dy, low, high), "test": rates(ts, ty, low, high)}
        boot = [rates(ts[i], ty[i], low, high) for i in task_samples(keys, 2000)]
        for m in ("accept_accuracy", "reject_accuracy"):
            vals = [b[m] for b in boot if b[m] is not None]
            row["test"][f"{m}_95"] = interval(vals) if vals else None
        result["judges"][name] = row
        for split in ("dev", "test"):
            r = row[split]
            lines.append(f"{name + ', ' + split:18s}{pct(r['accepted']):>10s}{pct(r['rejected']):>10s}{pct(r['review']):>10s}"
                         f"{pct(r['accept_accuracy']):>17s}{ci(r.get('accept_accuracy_95')):>15s}"
                         f"{pct(r['reject_accuracy']):>17s}{ci(r.get('reject_accuracy_95')):>15s}")
        lines.append(f"{'':18s}cut-offs: reject at or below {low:.6g}, accept at or above {high:.6g}")
    print("\n".join(lines))
    (ROOT / "results" / "review_band.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (ROOT / "results" / "review_band.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print("\nwrote results/review_band.json and .txt")


if __name__ == "__main__":
    main()
