"""The Qwen LLM judge on the graph text: the missing cell of "same success question, three inputs".

Same model, server, system prompt, success question and P(Yes) scoring as the Stage 1 Qwen judge; only the input
changes, to the graph text Jev read (data/graph_text_<split>.jsonl.gz, built by scripts/graph_text.py; not in git,
because it is page content, see DATA_TERMS.md).

  python -m verifier.qwen_graph run --split dev  --out $SAVE/qwen_graph    # needs the vLLM server
  python -m verifier.qwen_graph run --split test --out $SAVE/qwen_graph
  python -m verifier.qwen_graph score --out $SAVE/qwen_graph             # CPU; needs dev and test complete
"""
from __future__ import annotations

import argparse
import gzip
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from verifier.data import ROOT, official, read_jsonl
from verifier.metrics import auroc, best_threshold, interval, prf, task_samples
from verifier.models import LLM_MODEL, llm_request
from verifier.questions import PROMPTS
from verifier.requests import system_prompt
from verifier.runner import Runner

PROMPT = "neutral_reasoned"  # the Stage 1 choice for both judges (results/main/config.json)
SYSTEM = system_prompt("main", {"success": PROMPTS[PROMPT]})


def texts(split: str) -> dict[tuple, str]:
    with gzip.open(ROOT / "data" / f"graph_text_{split}.jsonl.gz", "rt", encoding="utf-8") as stream:
        return {tuple(r["key"]): r["text"] for r in map(json.loads, stream)}


def run(args) -> None:
    path = args.out / f"{args.split}_responses.jsonl"
    done = {tuple(r["key"]) for r in read_jsonl(path)} if path.exists() else set()
    wanted = official(args.split)
    todo = [(k, t) for k, t in texts(args.split).items() if k in wanted and k not in done]
    print(f"{args.split}: {len(todo)} requests ({len(done)} saved)")
    args.out.mkdir(parents=True, exist_ok=True)
    def ask(item):
        try:
            return item[0], llm_request(item[1], SYSTEM, LLM_MODEL, args.url)
        except Exception as error:  # a timeout or dropped connection: skip, and say so at the end
            return item[0], error

    failures = 0
    with ThreadPoolExecutor(max_workers=32) as pool, path.open("a", encoding="utf-8") as stream:  # Stage 1 used 32
        for n, (key, r) in enumerate(pool.map(ask, todo), 1):
            if isinstance(r, Exception):
                failures += 1
                continue
            stream.write(json.dumps({"key": list(key), "p": r["values"]["p"], "parsed": r["parsed"],
                                     "usage": r["usage"], "seconds": r["seconds"], "text": r["text"]}) + "\n")
            stream.flush()
            if n % 100 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    if failures:
        raise SystemExit(f"{failures} requests failed; run the same command again to send only those")
    print("done")


def stage1_qwen(keys: list[tuple], arm: str) -> np.ndarray:
    """Saved Stage 1 Qwen success scores (no requests are sent)."""
    runner = Runner(SimpleNamespace(out=ROOT / "results" / "main", cleaned=None, llm_model=LLM_MODEL, offline=True, mock=False))
    got = runner.collect("llm", keys, arm, "main", PROMPT)
    return np.array([got[k]["values"]["success"] for k in keys])


def score(args) -> None:
    data, unparsed = {}, {}
    for split in ("dev", "test"):
        labels = official(split)
        keys = list(labels)
        saved = {tuple(r["key"]): r for r in read_jsonl(args.out / f"{split}_responses.jsonl")}
        missing = [k for k in keys if k not in saved]
        if missing:
            raise SystemExit(f"{split}: {len(missing)} graph responses missing; run `run --split {split}` again")
        unparsed[split] = sum(not saved[k]["parsed"] for k in keys)  # counted as "no", as in Stage 1
        data[split] = {"keys": keys, "y": np.array([labels[k] for k in keys]),
                       "Qwen, raw": stage1_qwen(keys, "raw"), "Qwen, record": stage1_qwen(keys, "record"),
                       "Qwen, graph": np.array([saved[k]["p"] for k in keys])}
    dev, test = data["dev"], data["test"]
    au = lambda s, y: auroc(list(zip(s.tolist(), y.tolist())))
    samples = task_samples(test["keys"], 2000)
    y = test["y"]
    report = {"note": "Qwen3.8-27B, one success question, three inputs; cut chosen for best F1 on dev; task-bootstrap 95% CIs",
              "test_runs": len(y), "unparsed_graph_answers": unparsed}
    print(f"test: {len(y)} runs, {int(y.sum())} successes")
    for name in ("Qwen, raw", "Qwen, record", "Qwen, graph"):
        s, cut = test[name], best_threshold(dev[name], dev["y"])
        m = prf(s >= cut, y)
        report[name] = {"auroc": au(s, y), "auroc_95": interval([au(s[i], y[i]) for i in samples]), "dev_cut": cut, **m}
        r = report[name]
        print(f"  {name:13s} AUROC {r['auroc']:.3f} [{r['auroc_95'][0]:.3f}, {r['auroc_95'][1]:.3f}]  F1 {100 * m['f1']:.1f}")
    for a, b in (("graph", "raw"), ("graph", "record"), ("record", "raw")):
        sa, sb = test[f"Qwen, {a}"], test[f"Qwen, {b}"]
        d = [au(sa[i], y[i]) - au(sb[i], y[i]) for i in samples]
        report[f"{a} minus {b}"] = {"auroc": au(sa, y) - au(sb, y), "auroc_95": interval(d)}
        r = report[f"{a} minus {b}"]
        print(f"  {a} minus {b:7s} {r['auroc']:+.3f} [{r['auroc_95'][0]:+.3f}, {r['auroc_95'][1]:+.3f}]")
    (args.out / "report.json").write_text(json.dumps(report, indent=1))
    print("wrote", args.out / "report.json")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("run", help="ask Qwen the success question on every graph text of a split")
    r.add_argument("--split", choices=["dev", "test"], required=True)
    r.add_argument("--out", type=Path, required=True)
    r.add_argument("--url", default="http://localhost:8000/v1")
    s = sub.add_parser("score", help="AUROC and F1 for raw, record and graph on test")
    s.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    run(args) if args.command == "run" else score(args)


if __name__ == "__main__":
    main()
