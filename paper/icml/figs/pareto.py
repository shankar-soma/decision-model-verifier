"""Draws the dollar cost-accuracy frontier from outputs/graph/pareto.json (saved files only).
Two versions:
  pareto.pdf      main figure, one variant per family, chosen by a fixed rule (not by test results):
                  Jev = the short record (our main method), graph = the frozen variant, Qwen = the truncated raw input
                  (the planned LLM baseline), GPT-4o = the released judge; looping adds the free 3-action rule,
                  since no LLM judge has looping verdicts here.
  pareto_all.pdf  appendix figure, every method.
The frontier of each version is recomputed over the points it shows.
Usage (from paper/icml/figs): python pareto.py
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[3]
R = json.loads((ROOT / "outputs/graph/pareto.json").read_text(encoding="utf-8"))
STYLE = {"ours": ("#0072B2", "o", "ours (record / raw)"), "graph": ("#009E73", "s", "ours (graph)"),
         "released": ("#999999", "^", "released judges"), "free": ("#E69F00", "D", "no model")}
ZERO = 0.03  # where methods with no model cost are drawn on the log axis
TITLES = {"success": "Success", "side": "Side effect", "loop": "Looping"}

MAIN = {  # method -> (display name, label offset in points; negative dx = left, right-aligned)
    "success": {"Jev, record": ("Jev, record", (-6, 0)), "Qwen, raw": ("Qwen3.8, raw", (5, -4)),
                "Graph, frozen*": ("Graph (frozen)", (5, -4)), "GPT-4o": ("GPT-4o (released)", (-6, -7))},
    "side": {"Jev, per change": ("Jev, record (per change)", (6, -6)), "Qwen, whole run, raw": ("Qwen3.8, raw", (5, 0)),
             "Graph, frozen*": ("Graph (frozen)", (5, 0)), "GPT-4o": ("GPT-4o (released)", (0, -9))},
    "loop": {"Repeated 3 actions": ("Repeated 3 actions (rule)", (6, 7)), "Graph, frozen*": ("Graph (frozen)", (0, -9))},
}
ALL = {  # appendix: every method
    "success": {"Jev, record": (-5, 5), "Graph, whole-run w1": (3, -7), "Qwen, raw": (4, 4), "Qwen, record": (-4, -6),
                "Jev, raw": (-5, 2), "Graph, frozen*": (4, -3), "Full system": (4, -7), "NNetNav": (4, 0),
                "Qwen2.5-VL": (-5, 2), "GPT-4o": (-5, 3)},
    "side": {"Jev, per change": (5, -6), "Jev, whole run, record": (-5, 0), "Jev, whole run, raw": (-5, 0),
             "Qwen, whole run, raw": (5, 0), "Qwen, whole run, record": (4, -6), "Qwen, per change": (5, -3),
             "Graph, harm only": (-5, 2), "Graph, frozen*": (5, 0), "GPT-4o": (-5, -5)},
    "loop": {"Repeated 3 actions": (5, 4), "Detector (a)": (5, -6), "Always yes": (5, 0),
             "1 - success (record)": (5, 0), "Graph, frozen*": (-3, -8), "Graph, whole-run question": (3, -8)},
}
YLIM = {"success": (62, 78), "side": (10, 40), "loop": (66, 92)}


def frontier(pts):
    best, names = -1.0, set()
    for p in sorted(pts, key=lambda p: (p["usd_per_1000"], -p["f1"])):
        if p["f1"] > best:
            names.add(p["method"])
            best = p["f1"]
    return names


def gap(ax, pts, cheap, dear, y, text_dy):
    """Arrow from a cheap method to an expensive one, labelled with the cost multiple and the F1 difference."""
    a, b = pts[cheap], pts[dear]
    ax.annotate("", xy=(b["usd_per_1000"], y), xytext=(a["usd_per_1000"], y),
                arrowprops=dict(arrowstyle="<->", color="#b02a2a", lw=0.7, shrinkA=0, shrinkB=0), zorder=2)
    for q in (a, b):  # dotted drop from the arrow to each point
        ax.plot([q["usd_per_1000"]] * 2, [q["f1"], y], color="#b02a2a", lw=0.5, ls=(0, (1, 1.5)), zorder=1.8)
    mid = (a["usd_per_1000"] * b["usd_per_1000"]) ** 0.5
    text = f"{b['usd_per_1000'] / a['usd_per_1000']:.0f}× the cost, {b['f1'] - a['f1']:+.1f} F1".replace("-", "−")
    ax.text(mid, y + text_dy, text, ha="center", va="bottom", fontsize=5.8, color="#b02a2a", fontweight="bold")


def draw(selection: dict, main: bool, out: str) -> None:
    plt.rcParams.update({"font.family": "Arial", "pdf.fonttype": 42, "font.size": 6.5})
    fig, axes = plt.subplots(1, 3, figsize=(7.0, 2.25))
    for ax, label in zip(axes, ("success", "side", "loop")):
        pts = [p for p in R["labels"][label]["points"] if p["method"] in selection[label] or not main]
        on = frontier(pts)
        x = lambda p: max(p["usd_per_1000"], ZERO)
        fr = sorted([p for p in pts if p["method"] in on], key=lambda p: p["usd_per_1000"])
        xs, ys = [], []
        for i, p in enumerate(fr):  # staircase: holds F1 until the next frontier point
            xs += [x(p)] if i == 0 else [x(p), x(p)]
            ys += [p["f1"]] if i == 0 else [ys[-1], p["f1"]]
        xs.append(70); ys.append(ys[-1])
        ax.plot(xs, ys, color="#333333", lw=0.8, zorder=1)
        for p in pts:
            col, mk, _ = STYLE[p["family"]]
            front = p["method"] in on
            ax.scatter(x(p), p["f1"], s=(40 if main else 26) if front else (30 if main else 16), marker=mk, color=col,
                       zorder=3, edgecolor="black" if front else "white", linewidth=0.7 if front else 0.4)
            if main:
                name, off = selection[label][p["method"]]
            elif p["method"] in selection[label]:
                name, off = {"Graph, whole-run question": "Graph, whole run"}.get(p["method"], p["method"]), selection[label][p["method"]]
            else:
                continue
            ax.annotate(name, (x(p), p["f1"]), xytext=off, textcoords="offset points", fontsize=6 if main else 5.4,
                        color="#222222", va="center", ha="right" if off[0] < 0 else ("center" if off[0] == 0 else "left"))
        ax.set_xscale("log")
        ax.set_xlim(0.02, 80)
        ax.set_xticks([ZERO, 0.1, 0.3, 1, 3, 10, 30])
        ax.set_xticklabels(["free", "$0.1", "$0.3", "$1", "$3", "$10", "$30"], fontsize=5.8)
        ax.minorticks_off()
        ax.set_ylim(*YLIM[label])
        ax.set_title(TITLES[label], fontsize=7, fontweight="bold")
        ax.set_xlabel("$ per 1,000 runs (list prices)")
        ax.grid(axis="both", color="#eeeeee", lw=0.5)
        ax.set_axisbelow(True)
        for s in ("top", "right"):
            ax.spines[s].set_visible(False)
    by = {l: {p["method"]: p for p in R["labels"][l]["points"]} for l in ("success", "side")}
    gap(axes[0], by["success"], "Jev, record", "GPT-4o", 77.0, 0.15)
    gap(axes[1], by["side"], "Jev, per change", "GPT-4o", 38.6, 0.3)
    axes[0].set_ylabel("test F1")
    families = ("ours", "graph", "released", "free")
    handles = [plt.Line2D([], [], marker=STYLE[f][1], color=STYLE[f][0], ls="", markersize=4.5, label=STYLE[f][2]) for f in families]
    handles.append(plt.Line2D([], [], color="#333333", lw=0.8, label="frontier (outlined points)"))
    fig.legend(handles=handles, loc="lower center", ncol=5, frameon=False, fontsize=6, handletextpad=0.3, columnspacing=1.2)
    fig.subplots_adjust(left=0.06, right=0.99, top=0.9, bottom=0.27, wspace=0.22)
    fig.savefig(f"{out}.pdf")
    fig.savefig(f"{out}_preview.png", dpi=220)
    plt.close(fig)
    print(f"wrote {out}.pdf")


draw(MAIN, True, str(Path(__file__).resolve().parent / "pareto"))
draw(ALL, False, str(Path(__file__).resolve().parent / "pareto_all"))
