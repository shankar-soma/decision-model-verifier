"""Figures for the graph-verifier sections of the report. Reads saved results only (no model calls).

Usage: python -m verifier.graph.figures [--out paper/icml/figs]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt

from verifier.figures import BLUE, DARK, GREY, ORANGE, STYLE

G = Path("outputs/graph")
GREEN = "#2e7d4f"


def load(name: str) -> dict:
    return json.loads((G / name).read_text(encoding="utf-8"))


def _dots(ax, rows, xlabel, ref=None, xlim=None):
    """rows: (label, value, (lo, hi), colour). Drawn top to bottom."""
    for i, (label, v, ci, colour) in enumerate(rows):
        y = len(rows) - 1 - i
        ax.plot(ci, [y, y], color=colour, linewidth=1.4, solid_capstyle="round", zorder=2)
        ax.scatter([v], [y], s=26, color=colour, zorder=3, linewidths=0)
    ax.set_yticks(range(len(rows)))
    ax.set_yticklabels([r[0] for r in rows][::-1], fontsize=7)
    if ref is not None:
        ax.axvline(ref, color=GREY, linewidth=0.7, linestyle=(0, (3, 2)), zorder=1)
    if xlim:
        ax.set_xlim(*xlim)
    ax.set_xlabel(xlabel)
    ax.grid(True, axis="x", linewidth=0.4, color="#e4e4e4", zorder=0)
    ax.tick_params(axis="y", length=0)


def graph_test(out: Path) -> None:
    """Phase 6: frozen setup, test split only (held out). AUROC with task-bootstrap 95% intervals."""
    t = load("test_report_graph.json")["labels"]
    def row(label, name, colour):
        v = next(r for n, r in t[label]["variants"].items() if n.strip() == name)
        return (None, v["auroc"], tuple(v["auroc_95"]), colour)
    panels = [
        ("Success (295 of 1,106)", "success", [
            ("Report: record, whole-run", "BASELINE record, whole-run (report)", GREY),
            ("Graph: whole-run, wording 1", "graph, whole-run, wording 1 only", BLUE),
            ("Graph: per-requirement mean", "graph, per-requirement mean", BLUE),
            ("Graph: per-requirement min*", "graph, per-requirement min", BLUE),
            ("Graph: unit-weighted mix", "MAIN unit-weighted: mean(whole,min) + checklist + no loop at end", BLUE)]),
        ("Side effects (72 of 1,105)", "side", [
            ("Report: per change, worst", "BASELINE record, per change, worst (report)", GREY),
            ("Report: whole-run question", "BASELINE record, whole-run side question", GREY),
            ("Graph: harm x (1-need) + whole-run*", "MAIN harm x (1-need), visits, events max, + whole-run max", BLUE),
            ("Graph: harm only", "harm only (no need)", BLUE),
            ("Graph: without whole-run question", "without whole-run question", BLUE)]),
        ("Looping (584 of 1,106)", "loop", [
            ("1 - success (record)", "BASELINE 1 - success (record)", GREY),
            ("Detector (a), no model", "BASELINE detector (a) alone, no Jev", GREY),
            ("Graph: whole-run loop question", "graph, whole-run loop question", BLUE),
            ("Graph: detectors + Jev, wording 1*", "wording 1 only", BLUE)]),
    ]
    fig, axes = plt.subplots(3, 1, figsize=(5.6, 4.4), gridspec_kw={"height_ratios": [5, 5, 4]})
    lims = {"success": (0.82, 0.95), "side": (0.55, 0.82), "loop": (0.79, 0.96)}
    for ax, (title, label, spec) in zip(axes, panels):
        rows = [(lab,) + row(label, name, c)[1:] for lab, name, c in spec]
        base = rows[0][1] if label != "loop" else rows[1][1]
        _dots(ax, rows, "AUROC on test" if label == "loop" else "", ref=base, xlim=lims[label])
        ax.set_title(title, fontsize=7.6, loc="left")
    fig.tight_layout(h_pad=0.8)
    fig.savefig(out / "graph_test.pdf")
    plt.close(fig)


def render_tradeoff(out: Path) -> None:
    """Exploratory, 272 runs: success AUROC and evidence kept against Jev input size, per render."""
    r = load("render_eval_v1.json")
    pts = [("A: phase 6 render", "A"), ("B: no intermediate pages", "B"), ("C1: lossless concise", "C1"),
           ("C2: C1 + relevance filter", "C2")]
    offsets = {"A": (-30, -13), "B": (6, -3), "C1": (6, 4), "C2": (-50, 6)}
    fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.5))
    for name, v in pts:
        x = r["sizes"][v]["mean_tokens"]
        au = r["variants"][f"{v}: mean(whole, checklist)"]["auroc"]
        colour = BLUE if v != "B" else ORANGE
        axes[0].scatter(x, au, s=30, color=colour, zorder=3, linewidths=0)
        axes[0].annotate(name, (x, au), xytext=offsets[v], textcoords="offset points", fontsize=6.8, color=DARK)
        kept = 100 * r["sizes"][v]["evidence_lines_kept"]
        axes[1].scatter(x, kept, s=30, color=colour, zorder=3, linewidths=0)
        axes[1].annotate(v, (x, kept), xytext=(6, -3), textcoords="offset points", fontsize=7, color=DARK)
    rec = r["record"]["auroc"]
    axes[0].scatter(3439, rec, s=30, color=GREY, marker="s", zorder=3, linewidths=0)
    axes[0].annotate("Report: record,\nwhole-run only", (3439, rec), xytext=(6, -14), textcoords="offset points",
                     fontsize=6.8, color=DARK)
    axes[0].set_xlabel("Mean Jev input tokens per run (graph text)")
    axes[0].set_ylabel("Success AUROC")
    axes[0].set_ylim(0.885, 0.932)
    axes[1].set_xlabel("Mean Jev input tokens per run (graph text)")
    axes[1].set_ylabel("Checklist-keyword lines kept (%)")
    axes[1].set_ylim(30, 104)
    for ax in axes:
        ax.set_xlim(0, 13500)
        ax.grid(True, linewidth=0.4, color="#e4e4e4", zorder=0)
    fig.tight_layout(w_pad=1.2)
    fig.savefig(out / "graph_render.pdf")
    plt.close(fig)


def c1_vs_report(out: Path) -> None:
    """Exploratory, dev + test: C1 minus the report, AUROC difference with task-bootstrap 95% intervals."""
    succ = load("render_eval_v1.json")["variants"]
    side = load("side_eval_c1.json")["variants"]
    loop = load("loop_eval_c1.json")["variants"]
    free = load("free_eval.json")
    d = lambda v, key="vs_record": (v[key], tuple(v[key + "_95"]))
    fr = lambda section, name, ref: (free[section][name][f"vs {ref}"][0], tuple(free[section][name][f"vs {ref}"][1]))
    rows = [
        ("Success: C1 whole-run question",) + d(succ["C1: whole-run"]) + (BLUE,),
        ("Success: C1 whole-run + checklist",) + d(succ["C1: mean(whole, checklist)"]) + (BLUE,),
        ("Success: report + C1 combined",) + fr("success", "#2 COMBINED: mean pct(report, C1)", "REPORT: whole-run (record)") + (BLUE,),
        ("Side: C1, frozen rule (need, visits)",) + d(side["C1: events max + whole-run max"], "vs_report") + (ORANGE,),
        ("Side: C1, harm only",) + d(side["C1: harm only, w1"], "vs_report") + (ORANGE,),
        ("Side: C1, harm only, no visits (post hoc)",) + d(side["C1: harm only, no visits"], "vs_report") + (ORANGE,),
        ("Looping: C1 whole-run question",) + d(loop["C1: whole-run loop question, w1"], "vs_report") + (GREEN,),
        ("Looping: C1 detectors + Jev",) + d(loop["C1: detectors + Jev, else whole-run"], "vs_report") + (GREEN,),
    ]
    fig, ax = plt.subplots(figsize=(5.6, 2.8))
    _dots(ax, rows, "AUROC difference, C1 minus the report (95% interval)", ref=0.0)
    fig.tight_layout()
    fig.savefig(out / "graph_c1_vs_report.pdf")
    plt.close(fig)


def loop_detectors(out: Path) -> None:
    """Free diagnostic on dev: precision and recall of each loop detector against the looping label."""
    vals = [("(a) no-progress repeat", 85.4, 89.1), ("(b) stale cycle, L0", 85.7, 52.2), ("(b) stale cycle, L1", 76.3, 48.9),
            ("(b) stale cycle, L2", 75.0, 26.1), ("(c) near-duplicate (lexical)", 63.6, 73.9), ("any detector", 69.2, 100.0)]
    fig, ax = plt.subplots(figsize=(5.0, 2.3))
    h = 0.36
    for i, (name, p, r) in enumerate(vals):
        y = len(vals) - 1 - i
        ax.barh(y + h / 2, p, height=h - 0.04, color=BLUE, label="Precision" if i == 0 else None)
        ax.barh(y - h / 2, r, height=h - 0.04, color=ORANGE, label="Recall" if i == 0 else None)
    ax.set_yticks(range(len(vals)))
    ax.set_yticklabels([v[0] for v in vals][::-1], fontsize=7)
    ax.set_xlim(0, 105)
    ax.set_xlabel("Percent, dev (92 looping runs of 195)")
    ax.axvline(47.2, color=GREY, linewidth=0.7, linestyle=(0, (3, 2)))
    ax.annotate("share of runs that loop", (47.2, -0.75), xytext=(3, 0), textcoords="offset points", fontsize=6.5, color=DARK)
    ax.legend(fontsize=7, frameon=False, loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2)
    ax.grid(True, axis="x", linewidth=0.4, color="#e4e4e4", zorder=0)
    ax.tick_params(axis="y", length=0)
    fig.tight_layout()
    fig.savefig(out / "graph_loop_detectors.pdf")
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("paper/icml/figs"))
    args = ap.parse_args()
    plt.rcParams.update(STYLE)
    args.out.mkdir(parents=True, exist_ok=True)
    graph_test(args.out)
    render_tradeoff(args.out)
    c1_vs_report(args.out)
    loop_detectors(args.out)
    print(f"wrote graph_test.pdf, graph_render.pdf, graph_c1_vs_report.pdf, graph_loop_detectors.pdf to {args.out}")


if __name__ == "__main__":
    main()
