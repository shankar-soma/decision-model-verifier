"""Draws the FASR reachability figure from outputs/graph/fasr_eval.json (saved scores only).
For each accept count n (top-n runs by score), the one-sided 95% Clopper-Pearson upper bound on FASR,
next to the bound with zero errors, the best any method could reach at n.

Usage: python paper/icml/figs/fasr_reach.py (writes next to this file)
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import beta

ROOT = Path(__file__).resolve().parents[3]
R = json.loads((ROOT / "outputs/graph/fasr_eval.json").read_text(encoding="utf-8"))
SHOW = [("Jev, short record", "#0072B2", "Jev, record", "-"),
        ("Jev, truncated raw input", "#E69F00", "Jev, raw", (0, (1, 1))),
        ("Qwen, truncated raw input", "#CC79A7", "Qwen, raw", (0, (4, 1, 1, 1))),
        ("Graph, per-requirement min (frozen)", "#009E73", "Graph (frozen)", "-")]

plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "font.size": 7})
fig, axes = plt.subplots(1, 2, figsize=(3.4, 1.9), sharey=True)
for ax, split, xmax in ((axes[0], "dev", 60), (axes[1], "test", 300)):
    xs = list(range(1, xmax + 1))
    ax.plot(xs, [beta.ppf(0.95, 1, n) for n in xs], color="#888888", lw=1.0, ls=(0, (3, 2)), label="zero errors")
    for name, col, short, ls in SHOW:
        c = [(n, u) for n, _, u in R["reach"][split][name]["curve"] if n <= xmax]
        ax.plot([n for n, _ in c], [u for _, u in c], color=col, lw=1.2, ls=ls, label=short)
    for t in (0.1, 0.2, 0.3):
        ax.axhline(t, color="#dddddd", lw=0.6, zorder=0)
    ax.set_xlim(0, xmax)
    ax.set_ylim(0, 0.6)
    ax.set_title(f"{split} ({R['runs'][split]} runs, {R['successes'][split]} successes)", fontsize=7)
    ax.set_xlabel("runs accepted (top n by score)")
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
axes[0].set_ylabel("95% upper bound on FASR")
axes[0].set_yticks([0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6])
axes[0].set_yticklabels(["0", "10%", "20%", "30%", "40%", "50%", "60%"])
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False, fontsize=6, handlelength=1.6, columnspacing=1.0)
fig.subplots_adjust(left=0.14, right=0.95, top=0.9, bottom=0.38, wspace=0.12)
fig.savefig(Path(__file__).resolve().parent / "fasr_reach.pdf")
fig.savefig(Path(__file__).resolve().parent / "fasr_reach_preview.png", dpi=220)
print("wrote fasr_reach.pdf")
