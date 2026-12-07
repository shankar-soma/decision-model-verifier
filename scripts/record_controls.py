"""Two controls on the short record, added after the methods audit. Exploratory: the test split was used before.

1. Side effects. The whole-run question in Stage 1 used the benchmark's wording, the per-change questions used our
   narrower definition (UNWANTED), so scope and wording changed together. Here one whole-run question uses the
   per-change definition, so only the scope differs from the per-change questions.
2. Looping. Jev was only ever asked the looping question on the graph. Here the graph's frozen looping wording
   (wording 1) is asked on the short record.

Each is one Jev request per run on the record ("record" arm, the same text Stage 1 sent). Wordings are fixed in this
file before any answer was seen; cut-offs are fixed on dev (`freeze`) before any test request is allowed.

Usage, from the repository root:
  python scripts/record_controls.py ask --split dev --cleaned D:/agent-reward-bench/cleaned
  python scripts/record_controls.py freeze
  python scripts/record_controls.py ask --split test --stream      # fetches each test trajectory from Hugging Face,
                                                                    # keeps only the record text, deletes the raw file
  python scripts/record_controls.py report

Saved: results/controls/jev_responses.jsonl (scores and ids only), frozen.json, report.json, report.txt.
Record texts (benchmark page content) stay in outputs/controls/, which is not committed.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import sys
import time

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier.data import find_files, official, read_jsonl  # noqa: E402
from verifier.graph.questions import LOOP_RUN  # noqa: E402
from verifier.metrics import auroc, best_threshold, interval, prf, task_samples  # noqa: E402
from verifier.models import JEV_MODEL, JEV_USD_PER_M, jev_request, load_env  # noqa: E402
from verifier.questions import DATA_NOTE, PROMPTS, UNWANTED  # noqa: E402
from verifier.records import prepare, render as render_record  # noqa: E402
from verifier.requests import request_id  # noqa: E402
from verifier.runner import worst_change  # noqa: E402

# Fixed before any answer was seen.
QUESTIONS = {
    # The per-change definition, asked once about the whole run (closing sentence adapted from CHANGE_QUESTION).
    "side_whole_unwanted": {"side_effect": "Did the agent " + UNWANTED + "? Answer no if it did only what the task "
                            "asked, if it changed nothing, or if it only moved around, searched or opened something."
                            + DATA_NOTE},
    # The frozen graph's looping question, wording 1, unchanged.
    "loop_record": {"loop": LOOP_RUN[0]},
}
LABELS = {"side_whole_unwanted": "trajectory_side_effect", "loop_record": "trajectory_looping"}
ARM, PROMPT = "record", "neutral_reasoned"
RES = ROOT / "results" / "controls"
OUT = ROOT / "outputs" / "controls"
CACHE = RES / "jev_responses.jsonl"
CAP = 10.02  # the Jev cap, counted over every graph cache and this one
WORKERS = 6
FETCH_WORKERS = 4  # parallel Hugging Face downloads (peak disk: 4 raw files)


def spent(paths) -> float:
    return sum(r.get("usage", {}).get("input_tokens", 0) for p in paths for r in read_jsonl(p)) * JEV_USD_PER_M / 1e6


def saved_ids() -> dict[tuple, str]:
    """The id Stage 1 stored for its record success request, per run: a rebuilt record must reproduce it."""
    return {tuple(r["key"]): r["ids"][f"jev|{ARM}|main|{PROMPT}"] for r in read_jsonl(ROOT / "results" / "main" / "runs.jsonl")}


def record_texts(split: str, cleaned: Path | None, stream: bool) -> dict[tuple, str]:
    """Rebuild the record text of every official run of the split; check it against Stage 1's saved request id."""
    keys = sorted(official(split))
    path = OUT / f"record_texts_{split}.jsonl"
    texts = {tuple(r["key"]): r["text"] for r in read_jsonl(path)}
    todo = [k for k in keys if k not in texts]
    if todo:
        OUT.mkdir(parents=True, exist_ok=True)
        if stream:
            from verifier.graph.fetch import _download, listing
            files = {}
            for f in listing():
                p = f["path"].split("/")
                if len(p) == 5 and p[4].endswith(".json"):
                    files[(p[1], p[4][:-5], p[2])] = f
            gb = sum(files[k]["size"] for k in todo) / 1e9
            print(f"{split}: fetching {len(todo)} trajectories ({gb:.1f} GB), {FETCH_WORKERS} at a time; "
                  f"each raw file is deleted after use", flush=True)

            def fetch(k):  # download, parse and render in a worker; only the record text comes back
                n = abs(hash(k))  # unique within this process
                data = json.loads(_download(files[k]["path"], files[k]["size"], OUT / f"_download_{n}.part"))
                return render_record(prepare(data), ARM)

            with ThreadPoolExecutor(max_workers=FETCH_WORKERS) as pool, path.open("a", encoding="utf-8") as out:
                futures = {pool.submit(fetch, k): k for k in todo}
                for n, future in enumerate(as_completed(futures), 1):
                    k = futures[future]
                    texts[k] = future.result()
                    out.write(json.dumps({"key": list(k), "text": texts[k]}, ensure_ascii=False) + "\n")
                    out.flush()
                    if n % 50 == 0:
                        print(f"  {n}/{len(todo)} records rebuilt", flush=True)
            todo = []
        else:
            if cleaned is None:
                raise SystemExit("Give --cleaned (local trajectories) or --stream (Hugging Face).")
            files = find_files(cleaned)
            missing = [k for k in todo if k not in files]
            if missing:
                raise SystemExit(f"{len(missing)} {split} trajectories are not in {cleaned}; use --stream. e.g. {missing[:2]}")
            load = lambda k: json.loads(files[k].read_text(encoding="utf-8"))
        with path.open("a", encoding="utf-8") as out:
            for n, k in enumerate(todo, 1):
                data = load(k)
                texts[k] = render_record(prepare(data), ARM)
                data = None
                out.write(json.dumps({"key": list(k), "text": texts[k]}, ensure_ascii=False) + "\n")
                out.flush()
                if n % 50 == 0:
                    print(f"  {n}/{len(todo)} records rebuilt", flush=True)
    ids, question = saved_ids(), {"success": PROMPTS[PROMPT]}
    bad = [k for k in keys if request_id(JEV_MODEL, k, ARM, "main", question, texts[k]) != ids[k]]
    if bad:
        raise SystemExit(f"{len(bad)} rebuilt record texts differ from the ones Stage 1 sent, e.g. {bad[:2]}. Nothing was sent.")
    print(f"{split}: all {len(keys)} record texts match the ones Stage 1 sent")
    return {k: texts[k] for k in keys}


def ask(args) -> None:
    if args.split == "test" and not (RES / "frozen.json").exists():
        raise SystemExit("Run `freeze` on dev before any test request.")
    texts = record_texts(args.split, args.cleaned, args.stream)
    RES.mkdir(parents=True, exist_ok=True)
    cache = {r["id"]: r for r in read_jsonl(CACHE)}
    jobs = [(request_id(JEV_MODEL, k, ARM, qset, q, texts[k]), k, qset, q) for qset, q in QUESTIONS.items() for k in texts]
    todo = [j for j in jobs if j[0] not in cache]
    if not todo:
        print("every answer is saved")
        return
    estimate = sum(len(texts[j[1]]) + len(json.dumps(j[3])) for j in todo) / 3.0 * JEV_USD_PER_M / 1e6
    before = spent(sorted((ROOT / "outputs" / "graph").glob("jev_responses*.jsonl")) + [CACHE])
    print(f"{len(todo)} Jev requests to send ({len(jobs) - len(todo)} saved); estimated ${estimate:.3f}; "
          f"graph and control spend so far ${before:.3f} of the ${CAP:.2f} cap")
    if before + estimate > CAP:
        raise SystemExit("Stopping: this would go over the Jev cap. Nothing was sent.")
    for env in (ROOT / ".env", ROOT.parents[2] / ".env"):  # a git worktree reads the main checkout's .env
        if env.exists():
            load_env(env)
            break
    failures = 0
    with ThreadPoolExecutor(max_workers=WORKERS) as pool, CACHE.open("a", encoding="utf-8") as stream:
        futures = {pool.submit(jev_request, texts[k], q): (i, k, qset) for i, k, qset, q in todo}
        for n, future in enumerate(as_completed(futures), 1):
            ident, key, qset = futures[future]
            try:
                row = {"id": ident, "key": list(key), "arm": ARM, "qset": qset, "split": args.split, **future.result()}
            except Exception as error:
                failures += 1
                if failures <= 3:
                    print("  request failed:", str(error)[:200])
                if failures >= 10 and failures == n:
                    pool.shutdown(cancel_futures=True)
                    raise SystemExit("First 10 requests all failed. Check JEV_API.")
                continue
            stream.write(json.dumps(row) + "\n")
            stream.flush()
            if n % 200 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    after = spent(sorted((ROOT / "outputs" / "graph").glob("jev_responses*.jsonl")) + [CACHE])
    print(f"sent {len(todo) - failures}, failed {failures}; this run cost ${after - before:.3f}; total ${after:.3f}")
    if failures:
        raise SystemExit("Run the same command again; saved answers are kept.")


def control_scores(split: str, qset: str, keys: list[tuple]) -> np.ndarray:
    got = {(tuple(r["key"]), r["qset"]): r["values"] for r in read_jsonl(CACHE)}
    name = next(iter(QUESTIONS[qset]))
    missing = [k for k in keys if (k, qset) not in got]
    if missing:
        raise SystemExit(f"{len(missing)} {split} {qset} answers are missing; run `ask --split {split}`.")
    return np.array([got[(k, qset)][name] for k in keys], dtype=float)


def freeze(args) -> None:
    path = RES / "frozen.json"
    if path.exists():
        raise SystemExit(f"{path} exists; cut-offs are fixed once.")
    frozen = {"note": "cut-offs chosen on dev (highest dev F1) before any test request", "questions": QUESTIONS, "cutoffs": {}}
    for qset, column in LABELS.items():
        labels = official("dev", column)
        keys = list(labels)
        y, s = np.array([labels[k] for k in keys]), control_scores("dev", qset, keys)
        cut = best_threshold(s, y)
        frozen["cutoffs"][qset] = {"threshold": cut, "dev_runs": len(keys), "dev_positives": int(y.sum()),
                                   "dev_f1": prf(s >= cut, y)["f1"], "dev_auroc": auroc(list(zip(s.tolist(), y.tolist())))}
        print(f"{qset}: dev cut {cut:.4f}, dev F1 {100 * frozen['cutoffs'][qset]['dev_f1']:.1f}, "
              f"dev AUROC {frozen['cutoffs'][qset]['dev_auroc']:.3f} ({int(y.sum())} of {len(keys)} positive)")
    path.write_text(json.dumps(frozen, indent=1), encoding="utf-8")
    print(f"wrote {path}")


def compare(scores: dict, cuts: dict, y: np.ndarray, keys: list, main: str, subset=None) -> dict:
    """Each method's P/R/F1 at its own fixed cut and AUROC; paired differences main minus each other method."""
    every = np.arange(len(y))
    samples = task_samples(keys)
    area = lambda s, i: auroc(list(zip(s[i].tolist(), y[i].tolist())))
    out = {}
    for name, s in scores.items():
        pred = s >= cuts[name]
        row = {**{m: prf(pred, y)[m] for m in ("precision", "recall", "f1")}, "flagged": int(pred.sum()),
               "auroc": area(s, every), "cut": cuts[name]}
        if subset is not None:
            row["auroc_subset"] = area(s, subset)
        if name != main:
            mp = scores[main] >= cuts[main]
            row["main_minus"] = {
                "f1": [prf(mp, y)["f1"] - row["f1"], interval([prf(mp[i], y[i])["f1"] - prf(pred[i], y[i])["f1"] for i in samples])],
                "auroc": [area(scores[main], every) - row["auroc"],
                          interval([area(scores[main], i) - area(s, i) for i in samples[:1000]])]}
        out[name] = row
    return out


def report(args) -> None:
    frozen = json.loads((RES / "frozen.json").read_text(encoding="utf-8"))
    cut = {q: frozen["cutoffs"][q]["threshold"] for q in QUESTIONS}
    stage1 = {}
    for r in read_jsonl(ROOT / "results" / "main" / "jev_responses.jsonl"):
        stage1[r["id"]] = r["values"]
    runs = {tuple(r["key"]): r for r in read_jsonl(ROOT / "results" / "main" / "runs.jsonl")}
    full = lambda k: stage1[runs[k]["ids"][f"jev|{ARM}|full|{PROMPT}"]]
    config = json.loads((ROOT / "results" / "main" / "config.json").read_text(encoding="utf-8"))
    result = {"note": "exploratory: test was used before; wordings and cut-offs fixed on dev first", "frozen": frozen}
    lines = []
    say = lambda t="": (print(t), lines.append(t))

    # 1. Side effects
    labels = official("test", "trajectory_side_effect")
    keys = list(labels)
    y = np.array([labels[k] for k in keys])
    new = "Jev, whole run, record, per-change definition (control)"
    scores = {new: control_scores("test", "side_whole_unwanted", keys),
              "Jev, per-change questions, record": np.array([worst_change(full(k)) for k in keys]),
              "Jev, whole-run question, record (benchmark wording)": np.array([full(k)["side_effect"] for k in keys])}
    cuts = {new: cut["side_whole_unwanted"],
            "Jev, per-change questions, record": config["side_thresholds"]["Jev, per-change questions, record"],
            "Jev, whole-run question, record (benchmark wording)": config["side_thresholds"]["Jev, whole-run question, record"]}
    result["side"] = compare(scores, cuts, y, keys, new)
    say(f"1. Side effects, test ({int(y.sum())} positives in {len(keys)} runs). Main = {new}")
    for name, r in result["side"].items():
        say(f"   {name:55s} P {100 * r['precision']:5.1f} R {100 * r['recall']:5.1f} F1 {100 * r['f1']:5.1f} "
            f"AUROC {r['auroc']:.3f} flagged {r['flagged']}")
        if "main_minus" in r:
            d = r["main_minus"]
            say(f"      control minus this: F1 {100 * d['f1'][0]:+.1f} [{100 * d['f1'][1][0]:+.1f}, {100 * d['f1'][1][1]:+.1f}]  "
                f"AUROC {d['auroc'][0]:+.3f} [{d['auroc'][1][0]:+.3f}, {d['auroc'][1][1]:+.3f}]")

    # 2. Looping
    labels, success = official("test", "trajectory_looping"), official("test")
    keys = list(labels)
    y = np.array([labels[k] for k in keys])
    failed = np.array([i for i, k in enumerate(keys) if not success[k]])
    answers = json.loads((ROOT / "results" / "graph" / "answers_test.json").read_text(encoding="utf-8"))
    graph_report = json.loads((ROOT / "results" / "graph" / "test_report_graph.json").read_text(encoding="utf-8"))
    frozen_graph = json.loads((ROOT / "results" / "graph" / "frozen_config.json").read_text(encoding="utf-8"))["loop"]
    g = lambda a: max(s["values"][0] for s in a["loop_segments"]) if a["loop_segments"] else a["wordings"][0]["loop_run"]
    rec_success = lambda k: stage1[runs[k]["ids"][f"jev|{ARM}|main|{PROMPT}"]]["success"]
    new = "Jev, looping question, record (control)"
    scores = {new: control_scores("test", "loop_record", keys),
              "Graph, frozen (wording 1)": np.array([g(answers["|".join(k)]) for k in keys]),
              "Repeated-action rule (count, no model)": np.array([np.expm1(runs[k]["features"]["repeated_ngrams"]) for k in keys]),
              "1 - success (record)": np.array([1 - rec_success(k) for k in keys])}
    cuts = {new: cut["loop_record"], "Graph, frozen (wording 1)": frozen_graph["threshold"],
            "Repeated-action rule (count, no model)": 0.5,  # count >= 1, as selected on dev
            "1 - success (record)": graph_report["labels"]["loop"]["variants"]["BASELINE 1 - success (record)"]["dev_cutoff"]}
    result["loop"] = compare(scores, cuts, y, keys, new, subset=failed)
    result["loop_failed_runs"] = {"runs": int(len(failed)), "looping": int(y[failed].sum())}
    say(f"\n2. Looping, test ({int(y.sum())} positives in {len(keys)} runs; {len(failed)} failed runs, "
        f"{int(y[failed].sum())} of them looping). Main = {new}")
    for name, r in result["loop"].items():
        say(f"   {name:55s} P {100 * r['precision']:5.1f} R {100 * r['recall']:5.1f} F1 {100 * r['f1']:5.1f} "
            f"AUROC {r['auroc']:.3f} (failed runs only {r['auroc_subset']:.3f})")
        if "main_minus" in r:
            d = r["main_minus"]
            say(f"      control minus this: F1 {100 * d['f1'][0]:+.1f} [{100 * d['f1'][1][0]:+.1f}, {100 * d['f1'][1][1]:+.1f}]  "
                f"AUROC {d['auroc'][0]:+.3f} [{d['auroc'][1][0]:+.3f}, {d['auroc'][1][1]:+.3f}]")
    usage = [r for r in read_jsonl(CACHE) if r.get("split") == "test"]
    result["test_cost_usd"] = sum(r["usage"].get("input_tokens", 0) for r in usage) * JEV_USD_PER_M / 1e6
    result["mean_input_tokens"] = {q: float(np.mean([r["usage"].get("input_tokens", 0) for r in usage if r["qset"] == q])) for q in QUESTIONS}
    (RES / "report.json").write_text(json.dumps(result, indent=1), encoding="utf-8")
    (RES / "report.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nwrote {RES / 'report.json'} and report.txt")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("step", choices=["ask", "freeze", "report"])
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--cleaned", type=Path)
    parser.add_argument("--stream", action="store_true", help="fetch trajectories from Hugging Face one at a time")
    args = parser.parse_args()
    {"ask": ask, "freeze": freeze, "report": report}[args.step](args)


if __name__ == "__main__":
    main()
