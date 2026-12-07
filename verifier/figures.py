from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("pdf")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
BLUE, ORANGE, GREY, DARK = "#1f5aa6", "#d1701b", "#8a8a8a", "#222222"
STYLE = {"font.family": "serif", "mathtext.fontset": "cm", "font.size": 8, "pdf.fonttype": 42,
         "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6}


def tokens_f1(report: dict, out: Path) -> None:
    """Success F1 against mean input tokens per run."""
    fig, ax = plt.subplots(figsize=(5.5, 2.9))
    ours = [  # label, system in the report, cost row, colour, marker, label offset
        ("Jev, short record", "Jev, record", "Jev, record", BLUE, "o", (-8, 9)),
        ("Jev, raw input", "Jev, raw", "Jev, raw", BLUE, "s", (-12, -13)),
        ("Qwen, raw input", "LLM judge, raw (baseline)", "LLM judge, raw (baseline)", ORANGE, "s", (7, -3)),
        ("Full system", "Ours (full)", "Ours (full)", BLUE, "D", (4, 8))]
    released = [  # label, name in the benchmark paper, name of its judge files, marker, label offset
        ("GPT-4o", "GPT-4o (A)", "gpt-4o-noscreen", "^", (7, 0)),
        ("Qwen2.5-VL", "Qwen2.5-VL (A)", "qwen-2.5-vl-noscreen", "^", (-18, 7)),
        ("Claude 3.7", "Claude 3.7 Sonnet (A)", "claude-3.7-sonnet-noscreen", "^", (7, 3)),
        ("Llama 3.3", "Llama 3.3 (A)", "llama-3.3-70b-noscreen", "^", (-40, 4)),
        ("GPT-4o mini", "GPT-4o Mini (A)", "gpt-4o-mini-noscreen", "^", (-58, -2)),
        ("AER-C", "AER-C", "aer", "v", (-36, -2)),
        ("AER-V", "AER-V", "aerv", "v", (-4, -13)),
        ("NNetNav", "NNetNav", "nnetnav", "v", (7, -2))]
    points = [(label, report["cost_per_run"][cost]["input_tokens"], 100 * report["systems"][system]["f1"], c, m, o)
              for label, system, cost, c, m, o in ours]
    points += [(label, report["released_usage"][files]["input_tokens"], report["paper_reported"][paper][2], GREY, m, o)
               for label, paper, files, m, o in released if files in report["released_usage"]]
    for name, x, y, colour, marker, offset in points:
        ax.scatter(x, y, s=34, c=colour, marker=marker, zorder=3, linewidths=0)
        ax.annotate(name, (x, y), xytext=offset, textcoords="offset points", fontsize=7.2, color=DARK)
    ax.set_xlim(0, 13800)
    ax.set_ylim(63, 77.5)
    ax.set_xlabel("Mean input tokens per judged run")
    ax.set_ylabel("Success F1 on test")
    ax.grid(True, linewidth=0.4, color="#e4e4e4", zorder=0)
    fig.tight_layout()
    fig.savefig(out / "tokens_f1.pdf")


PARTS = [("Short record (use raw input)", "- record (raw input)"), ("Change list", "- change list"),
         ("Page content", "- page content"), ("Checklist questions", "- checklist questions"),
         ("Side-effect questions", "- side-effect questions"), ("Rule features", "- rule features"),
         ("Second judge", "- second judge"), ("Fitted combiner (use average)", "- fitted combiner (average)")]


def ablation_full(report: dict, out: Path) -> None:
    """The full system with one part removed, on the reported dev split."""
    fig, axes = plt.subplots(1, 2, figsize=(5.5, 2.7), sharey=True)
    for ax, key, title in ((axes[0], "f1_change", "Change in F1"), (axes[1], "precision_change", "Change in precision")):
        for i, (_, name) in enumerate(PARTS):
            entry = report["ablations"][name][key]
            low, high = (100 * v for v in entry["ci95"])
            ax.plot([low, high], [i, i], color=BLUE, linewidth=1.2)
            ax.plot(100 * entry["estimate"], i, "o", markersize=4.5, color=BLUE,
                    markerfacecolor=BLUE if low > 0 or high < 0 else "white")
        ax.axvline(0, color=DARK, linewidth=0.7, linestyle=(0, (3, 2)))
        ax.set_title(title, fontsize=8.5)
        ax.set_xlabel("Points against the full system")
        ax.grid(True, axis="x", linewidth=0.4, color="#e4e4e4")
        ax.set_xlim(-8, 22)
    axes[0].set_yticks(range(len(PARTS)), [label for label, _ in PARTS])
    axes[0].invert_yaxis()
    axes[0].tick_params(axis="y", length=0)
    axes[0].set_ylabel("Part removed or replaced")
    fig.tight_layout()
    fig.savefig(out / "ablation_full.pdf")


def fold_splits(folds: dict, out: Path) -> None:
    """Test F1 of each system variant over random dev splits."""
    rows = [("Full system", "Ours (full)")] + [("No " + label[0].lower() + label[1:], name) for label, name in PARTS]
    rows[1] = ("Raw input, not short record", PARTS[0][1])
    rows[-1] = ("Average, not fitted combiner", PARTS[-1][1])
    fig, ax = plt.subplots(figsize=(5.5, 2.9))
    for i, (_, name) in enumerate(rows):
        entry = folds["variants"][name]
        values = [100 * v for v in entry["f1_by_split"]]
        jitter = [i + 0.22 * (((j * 7) % 11) / 10 - 0.5) * 2 for j in range(len(values))]
        ax.scatter(values, jitter, s=9, c=BLUE, alpha=0.35, linewidths=0, zorder=3)
        ax.scatter(100 * entry["reported_f1"], i, s=42, marker="D", facecolor="none", edgecolor=ORANGE, linewidth=1.3, zorder=4)
    alone = 100 * folds["jev_record_alone"]["f1"]
    ax.axvline(alone, color=DARK, linewidth=0.8, linestyle=(0, (3, 2)))
    ax.annotate("Jev alone", (alone, -0.9), xytext=(3, 0), textcoords="offset points", fontsize=7.2, color=DARK)
    ax.set_yticks(range(len(rows)), [label for label, _ in rows])
    ax.set_ylim(len(rows) - 0.5, -1.3)
    ax.tick_params(axis="y", length=0)
    ax.set_xlabel("Success F1 on test (dots: random dev splits, diamond: reported split)")
    ax.grid(True, axis="x", linewidth=0.4, color="#e4e4e4", zorder=0)
    fig.tight_layout()
    fig.savefig(out / "fold_splits.pdf")


def side_effects(per_change: dict, out: Path) -> None:
    labels = ["Whole run\nraw input", "Whole run\nshort record", "Per change\nshort record"]
    kinds = ["whole run, raw", "whole run, record", "per change, record"]
    fig, ax = plt.subplots(figsize=(4.4, 2.3))
    for offset, judge, colour, name in ((-0.19, "Jev", BLUE, "Jev (decision model)"), (0.19, "Qwen", ORANGE, "Qwen (LLM judge)")):
        values = [100 * per_change["detectors"][f"{judge} {kind}"]["f1"] for kind in kinds]
        bars = ax.bar([i + offset for i in range(3)], values, 0.36, color=colour, label=name, zorder=3)
        ax.bar_label(bars, fmt="%.1f", fontsize=7.2, padding=1)
    ax.set_xticks(range(3), labels)
    ax.set_ylabel("Side-effect F1 on test")
    ax.set_ylim(0, 43)
    ax.tick_params(axis="x", length=0)
    ax.grid(True, axis="y", linewidth=0.4, color="#e4e4e4", zorder=0)
    ax.legend(frameon=False, fontsize=7.5, loc="upper left")
    fig.tight_layout()
    fig.savefig(out / "side_effects.pdf")


def draw(results: Path, out: Path) -> None:
    plt.rcParams.update(STYLE)
    out.mkdir(parents=True, exist_ok=True)
    read = lambda name: json.loads((results / name).read_text())
    report = read("main/test_report.json")
    if not report.get("released_usage"):  # rebuilt without the judgment files: use our published token counts
        report["released_usage"] = json.loads((ROOT / "results" / "main" / "test_report.json").read_text())["released_usage"]
    tokens_f1(report, out)
    ablation_full(report, out)
    fold_splits(read("main/folds.json"), out)
    side_effects(read("per_change/qwen_per_change.json"), out)
    print("figures written to", out)


def main() -> None:
    parser = argparse.ArgumentParser(description="Judge recorded web agent runs for success and side effects.", formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--results", type=Path, default=ROOT / "results")
    parser.add_argument("--out", type=Path, default=ROOT / "paper" / "icml" / "figs")
    args = parser.parse_args()
    draw(args.results, args.out)


if __name__ == "__main__":
    main()
