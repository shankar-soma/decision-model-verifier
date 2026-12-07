"""Write every Stage 1 number the paper prints into a LaTeX file, so the paper cannot drift from the results.

Reads only the saved result files (results/main, results/per_change); no model calls.

    python -m verifier.paper_numbers            # writes paper/icml/generated/stage1_numbers.tex

In the paper, load it once in the preamble with \\input{generated/stage1_numbers} and print a value with \\res{key},
for example \\res{jevrec.f1} or \\res{abl.checks.df1}. A key that does not exist prints a bold ??key in the PDF.
Run with --list to see every key and its value.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from verifier.data import ROOT, official
from verifier.metrics import task_group

# Our success systems: key -> name in test_report.json, and the timing call that gives its input tokens.
SYSTEMS = {"jevrec": ("Jev, record", "jev record main"), "jevraw": ("Jev, raw", "jev raw main"),
           "qwenraw": ("LLM judge, raw (baseline)", "llm raw main"), "qwenrec": ("LLM judge, record", "llm record main"),
           "full": ("Ours (full)", None)}
ABLATIONS = {"raw": "- record (raw input)", "changes": "- change list", "pages": "- page content",
             "checks": "- checklist questions", "side": "- side-effect questions", "rules": "- rule features",
             "second": "- second judge", "average": "- fitted combiner (average)"}
# Released judges as printed in the success table: key -> (published P/R/F1 name, released_usage name).
RELEASED = {"gptfo": ("GPT-4o (A)", "gpt-4o-noscreen"), "qwenvl": ("Qwen2.5-VL (A)", "qwen-2.5-vl-noscreen"),
            "claude": ("Claude 3.7 Sonnet (A)", "claude-3.7-sonnet-noscreen"), "llama": ("Llama 3.3 (A)", "llama-3.3-70b-noscreen"),
            "gptmini": ("GPT-4o Mini (A)", "gpt-4o-mini-noscreen"), "aerc": ("AER-C", "aer"), "aerv": ("AER-V", "aerv"),
            "nnetnav": ("NNetNav", "nnetnav"), "rule": ("Rule-based (official)", None)}
SIDE = {"jevchange": ("Jev, per-change questions, record", "Jev per change, record"),
        "jevwhole": ("Jev, whole-run question, record", "Jev whole run, record"),
        "jevwholeraw": ("Jev, whole-run question, raw input", "Jev whole run, raw"),
        "qwenchange": (None, "Qwen per change, record"), "qwenwhole": (None, "Qwen whole run, record"),
        "qwenwholeraw": ("LLM judge, whole-run question, raw (baseline)", "Qwen whole run, raw"),
        "review": ("Jev per-change flags, confirmed by LLM review", None),
        "gptfo": ("released: gpt-4o-noscreen", None)}


def pt(x: float) -> str:
    """A rate as points with one decimal: 0.7321 -> 73.2."""
    return f"{100 * x:.1f}"


def signed(x: float) -> str:
    return f"${'+' if x >= 0 else '-'}{abs(100 * x):.1f}$"


def signed3(x: float) -> str:
    """An AUROC difference: $+.035$ style is not used; the paper prints $+0.035$."""
    return f"${'+' if x >= 0 else '-'}{abs(x):.3f}$"


def interval(ci, fmt=signed) -> str:
    return f"[{fmt(ci[0])}, {fmt(ci[1])}]"


def auroc(x: float) -> str:
    return f"{x:.3f}"[1:] if x < 1 else "1.000"


def count(x: float) -> str:
    """1234.6 -> 1{,}235"""
    return f"{round(x):,}".replace(",", "{,}")


def _rows(tree) -> list[dict]:
    """Every dict with a "method" field anywhere in a JSON tree."""
    if isinstance(tree, dict):
        return ([tree] if "method" in tree else []) + [r for v in tree.values() for r in _rows(v)]
    if isinstance(tree, list):
        return [r for v in tree for r in _rows(v)]
    return []


def collect() -> dict[str, str]:
    main, change = ROOT / "results" / "main", ROOT / "results" / "per_change"
    report = json.loads((main / "test_report.json").read_text())
    follow = json.loads((main / "followup.json").read_text())
    folds = json.loads((main / "folds.json").read_text())
    config = json.loads((main / "config.json").read_text())
    per_change = json.loads((change / "qwen_per_change.json").read_text())
    out: dict[str, str] = {}

    # ---- success, our runs
    for key, (name, call) in SYSTEMS.items():
        s = report["systems"][name]
        out.update({f"{key}.p": pt(s["precision"]), f"{key}.r": pt(s["recall"]), f"{key}.f1": pt(s["f1"]),
                    f"{key}.ci": f"[{pt(s['f1_ci95'][0])}, {pt(s['f1_ci95'][1])}]", f"{key}.auroc": auroc(s["auroc"]),
                    f"{key}.devf1": pt(config["variants"][name]["dev_f1"]) if name in config["variants"] else ""})
        if s.get("second_judge_share") is not None:
            out[f"{key}.share"] = f"{100 * s['second_judge_share']:.0f}\\%"
        for bench, m in s["by_benchmark"].items():
            out[f"{key}.bench.{bench}"] = pt(m["f1"])
    for key, (name, call) in SYSTEMS.items():
        cost = report["cost_per_run"].get(name)
        source = cost if cost is not None else report["calls"][call]
        out[f"{key}.tokens"] = count(source["input_tokens"])
        out[f"{key}.out"] = count(source["output_tokens"])
        out[f"{key}.seconds"] = f"{source['median_seconds']:.2f}"
        if cost is not None:
            out[f"{key}.fee"] = "none" if not cost["jev_usd_per_1000"] else f"\\${cost['jev_usd_per_1000']:.3f}"
    out["tokens.saving"] = f"{100 * (1 - report['calls']['jev record main']['input_tokens'] / report['calls']['jev raw main']['input_tokens']):.0f}\\%"
    out["prep.seconds"] = f"{report['input_preparation_seconds_median']:.2f}"

    # ---- released judges (published P/R/F1; our count of their released tokens)
    for key, (paper_name, usage) in RELEASED.items():
        p, r, f = report["paper_reported"][paper_name]
        out.update({f"rel.{key}.p": f"{p:.1f}", f"rel.{key}.r": f"{r:.1f}", f"rel.{key}.f1": f"{f:.1f}",
                    f"rel.{key}.tokens": count(report["released_usage"][usage]["input_tokens"]) if usage else "none"})

    # ---- paired success differences
    pairs = {"jevrec-qwenraw": follow["paired"]["Jev, record minus LLM judge, raw (baseline)"],
             "jevrec-jevraw": follow["paired"]["Jev, record minus Jev, raw"],
             "jevrec-gptfo": follow["paired"]["Jev, record minus released: gpt-4o-noscreen"],
             "jevrec-rule": follow["paired"]["Jev, record minus released: Rule-based (functional)"],
             "full-qwenraw": report["comparisons"]["Ours minus LLM judge, raw (baseline)"],
             "full-gptfo": report["comparisons"]["Ours minus released: gpt-4o-noscreen"]}
    for key, row in pairs.items():
        for m in ("f1", "precision"):
            short = "f1" if m == "f1" else "p"
            out[f"pair.{key}.{short}"] = signed(row[m]["estimate"])
            out[f"pair.{key}.{short}.ci"] = interval(row[m]["ci95"])
            out[f"pair.{key}.{short}.lo"] = signed(row[m]["ci95"][0])
    for key, b in (("jevrec-jevraw", "Jev, raw"), ("jevrec-qwenraw", "LLM judge, raw (baseline)")):
        row = follow["auroc_paired"][f"Jev, record minus {b}"]
        out[f"pair.{key}.auroc"] = signed3(row["estimate"])
        out[f"pair.{key}.auroc.ci"] = interval(row["ci95"], signed3)
    out["preset.passed"] = "passed" if report["preset_criterion"]["passed"] else "not passed"

    # ---- ablations (axis D) on the reported split
    for key, name in ABLATIONS.items():
        s, a = report["systems"][name], report["ablations"][name]
        out.update({f"abl.{key}.p": pt(s["precision"]), f"abl.{key}.r": pt(s["recall"]), f"abl.{key}.f1": pt(s["f1"]),
                    f"abl.{key}.df1": signed(a["f1_change"]["estimate"]), f"abl.{key}.df1.ci": interval(a["f1_change"]["ci95"]),
                    f"abl.{key}.dp": signed(a["precision_change"]["estimate"]), f"abl.{key}.dp.ci": interval(a["precision_change"]["ci95"]),
                    f"abl.{key}.share": f"{100 * s['second_judge_share']:.0f}\\%"})
        # ... and over 50 random dev splits
        f = folds["variants"][name]
        out.update({f"folds.{key}.df1.median": signed(f["f1_change"]["median"]),
                    f"folds.{key}.df1.below": f"{100 * (1 - f['f1_change']['share_above_zero']):.0f}\\%",
                    f"folds.{key}.df1.above": f"{100 * f['f1_change']['share_above_zero']:.0f}\\%",
                    f"folds.{key}.dp.median": signed(f["precision_change"]["median"]),
                    f"folds.{key}.dp.below": f"{100 * (1 - f['precision_change']['share_above_zero']):.0f}\\%"})
    full = folds["variants"]["Ours (full)"]
    out.update({"folds.n": str(folds["seeds"] if isinstance(folds["seeds"], int) else len(folds["seeds"])),
                "folds.full.median": pt(full["f1_median"]), "folds.full.min": pt(full["f1_min"]),
                "folds.full.max": pt(full["f1_max"]), "folds.full.beatsjev": f"{100 * folds['full_beats_jev_alone_share']:.0f}\\%",
                "folds.average.f1": pt(folds["variants"]["- fitted combiner (average)"]["reported_f1"])})

    # ---- FASR: dev certificates applied to test, and the same share accepted by every method
    qwen = follow["fasr"]["LLM judge, raw (baseline) @ 0.3"]
    out.update({"fasr.qwen.accepts": str(qwen["test"]["accepted"]), "fasr.qwen.wrong": str(qwen["test"]["false_accepts"]),
                "fasr.qwen.rate": pt(qwen["test"]["fasr"]), "fasr.qwen.upper": pt(qwen["test_upper"])})
    share_names = {"jevrec": "Jev, record", "jevraw": "Jev, raw", "qwenraw": "LLM judge, raw (baseline)", "full": "Ours (full)"}
    for key, name in share_names.items():
        for share, value in follow["top_share_fasr"][name].items():
            out[f"topfasr.{key}.{round(100 * float(share))}"] = pt(value)

    # ---- side effects
    side = report["side_effects"]
    for key, (report_name, change_name) in SIDE.items():
        if report_name:
            s = side["systems"][report_name]
            out.update({f"side.{key}.p": pt(s["precision"]), f"side.{key}.r": pt(s["recall"]), f"side.{key}.f1": pt(s["f1"]),
                        f"side.{key}.flagged": str(s["accepted"]), f"side.{key}.auroc": auroc(s["auroc"]) if s["auroc"] is not None else ""})
        if change_name:
            d = per_change["detectors"][change_name]
            out.update({f"side.{key}.p": pt(d["precision"]), f"side.{key}.r": pt(d["recall"]), f"side.{key}.f1": pt(d["f1"]),
                        f"side.{key}.flagged": str(d["accepted"]), f"side.{key}.auroc": auroc(d["auroc"]),
                        f"side.{key}.tokens": count(d["tokens"])})
    out.update({"side.n": count(side["n"]), "side.positives": str(side["positives"])})
    side_pairs = {"jevwhole": follow["side"]["Jev, whole-run question, record"],
                  "jevwholeraw": follow["side"]["Jev, whole-run question, raw input"],
                  "qwenwholeraw": follow["side"]["LLM judge, whole-run question, raw (baseline)"],
                  "gptfo": follow["side"]["released: gpt-4o-noscreen"]}
    for key, row in side_pairs.items():
        for m in ("f1", "recall", "auroc"):
            if m in row:
                fmt = signed3 if m == "auroc" else signed
                out[f"sidepair.{key}.{m}"] = fmt(row[m][0])
                out[f"sidepair.{key}.{m}.ci"] = interval(row[m][1], fmt)
    qrow = per_change["paired"]["Jev per change, record - Qwen per change, record"]
    for m in ("f1", "recall", "auroc"):
        fmt = signed3 if m == "auroc" else signed
        out[f"sidepair.qwenchange.{m}"] = fmt(qrow[m][0])
        out[f"sidepair.qwenchange.{m}.ci"] = interval(qrow[m][1], fmt)
    qq = per_change["paired"]["Qwen per change, record - Qwen whole run, record"]
    out["sidepair.qwen-change-whole.f1"] = signed(qq["f1"][0])
    out["sidepair.qwen-change-whole.f1.ci"] = interval(qq["f1"][1])

    # ---- data
    test = official("test")
    out.update({"test.runs": count(len(test)), "test.successes": str(sum(test.values())),
                "test.tasks": str(len({task_group(k) for k in test})),
                "dev.runs": str(len(official("dev"))), "dev.successes": str(sum(official("dev").values()))})

    # ---- dollars per 1,000 runs as priced on the Pareto plot (python -m verifier.graph.pareto), if built
    pareto = ROOT / "outputs" / "graph" / "pareto.json"
    if pareto.exists():
        found = [r for r in _rows(json.loads(pareto.read_text())) if r.get("method") == "Full system"]
        if found:
            out["full.usd"] = f"{found[0]['usd_per_1000']:.2f}"

    # ---- record controls from the methods audit (scripts/record_controls.py), if run
    controls = ROOT / "results" / "controls" / "report.json"
    if controls.exists():
        c = json.loads(controls.read_text())
        for label, main_name, others in (
                ("side", "Jev, whole run, record, per-change definition (control)",
                 {"change": "Jev, per-change questions, record", "bench": "Jev, whole-run question, record (benchmark wording)"}),
                ("loop", "Jev, looping question, record (control)",
                 {"graph": "Graph, frozen (wording 1)", "rule": "Repeated-action rule (count, no model)", "fail": "1 - success (record)"})):
            m = c[label][main_name]
            out.update({f"ctrl.{label}.p": pt(m["precision"]), f"ctrl.{label}.r": pt(m["recall"]),
                        f"ctrl.{label}.f1": pt(m["f1"]), f"ctrl.{label}.auroc": auroc(m["auroc"])})
            if "auroc_subset" in m:
                out[f"ctrl.{label}.auroc.failed"] = auroc(m["auroc_subset"])
            for short, name in others.items():
                d = c[label][name]["main_minus"]
                out.update({f"ctrl.{label}-{short}.f1": signed(d["f1"][0]), f"ctrl.{label}-{short}.f1.ci": interval(d["f1"][1]),
                            f"ctrl.{label}-{short}.auroc": signed3(d["auroc"][0]),
                            f"ctrl.{label}-{short}.auroc.ci": interval(d["auroc"][1], signed3)})

    # ---- test F1 at both ends of each cut's dev gap (scripts/threshold_gap.py), if run
    gap = ROOT / "results" / "threshold_gap.json"
    if gap.exists():
        slugs = {"Jev, record": "jevrec", "Jev, truncated raw": "jevraw", "Qwen, truncated raw": "qwenraw",
                 "Qwen, record": "qwenrec", "Jev, per-change questions, record": "jevchange",
                 "Jev, whole run, benchmark wording, record": "jevwhole",
                 "Jev, whole run, per-change definition, record (control)": "ctrlside",
                 "Jev, looping question, record (control)": "ctrlloop",
                 "Graph, graph, per-requirement min (frozen)": "graphsucc",
                 "Graph, graph, whole-run, wording 1 only": "graphwhole"}
        for rows in json.loads(gap.read_text()).values():
            for name, r in rows.items():
                slug = slugs.get(name) or ("graphside" if name.startswith("Graph, MAIN") else "graphloop" if "wording 1 only (frozen)" in name else None)
                if slug:
                    out.update({f"gap.{slug}.low": f"{r['test_f1_low_end']:.1f}", f"gap.{slug}.high": f"{r['test_f1_high_end']:.1f}",
                                f"gap.{slug}.inside": str(r["test_runs_in_gap"])})
    return out


def write(values: dict[str, str], path: Path) -> None:
    lines = ["% Generated by `python -m verifier.paper_numbers` from results/main and results/per_change. Do not edit.",
             "\\makeatletter",
             "\\providecommand{\\res}[1]{\\ifcsname res@#1\\endcsname\\csname res@#1\\endcsname\\else\\textbf{??#1}\\fi}"]
    lines += [f"\\@namedef{{res@{k}}}{{{v}}}" for k, v in sorted(values.items()) if v != ""]
    lines.append("\\makeatother")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, default=ROOT / "paper" / "icml" / "generated" / "stage1_numbers.tex")
    ap.add_argument("--list", action="store_true", help="print every key and value")
    args = ap.parse_args()
    values = collect()
    write(values, args.out)
    if args.list:
        for k, v in sorted(values.items()):
            print(f"{k:40s} {v}")
    print(f"wrote {len(values)} values to {args.out}")


if __name__ == "__main__":
    main()
