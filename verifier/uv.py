"""Microsoft's Universal Verifier (MMRubricAgent in ../fara) as a baseline on AgentRewardBench.

UV itself runs via fara's verify_trajectories.py; this module prepares its inputs and scores its outputs.
UV sees what our judges see: goal, actions, the page after each action, final answer. Never the agent's reasoning
(the dataset has it; left out on purpose), the accessibility tree, labels or rewards. The start page is not sent.

  python -m verifier.uv pick    --split dev --per-benchmark 2 --out results/uv/runs/dev_pilot.json
  python -m verifier.uv shard   --split test --size 79 --out-dir results/uv/runs/test_shards
  python -m verifier.uv fetch   --runs results/uv/runs/dev_pilot.json --data $D
  python -m verifier.uv convert --runs results/uv/runs/dev_pilot.json --data $D --out $UV/dev_pilot
  python -m verifier.uv meter   --label "pilot start" --out $UV/usage.jsonl
  python ../fara/webeval/scripts/verify_trajectories.py --input $UV/dev_pilot --task-data $UV/dev_pilot/tasks.json \
      --task-data-format om2w --eval-config results/uv/endpoint/qwen.json \
      --judge-model Qwen/Qwen3.8-27B --o4mini-model Qwen/Qwen3.8-27B --processes 4
  python -m verifier.uv collect --uv-dir $UV/dev_pilot --runs results/uv/runs/dev_pilot.json --out $UV/dev_pilot_scored \
      --backend-note "G4, bf16, vLLM 0.34.0, thinking off"
"""
from __future__ import annotations

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from verifier.data import ROOT, find_files, official, read_jsonl
from verifier.metrics import auroc, interval, prf, task_samples
from verifier.runner import Runner
from verifier.trajectory import parse_trajectory

SEP = "__"
CLICKS = {"click", "double_click", "check", "uncheck", "select_option"}


def folder_name(key: tuple) -> str:
    assert not any(SEP in part for part in key), key
    return SEP.join(key)


def to_fara(action: dict) -> tuple[str, dict]:
    """A parsed BrowserGym action as a Fara action name and arguments. The raw call is always kept."""
    kind, args, out = action["type"], action["args"], {"browsergym_action": action["raw"]}
    target = f"{action['target_role']} '{action['target_name']}'" if action["target_role"] else action["target_id"]
    if kind in CLICKS:
        name = "left_click"
        out["target"] = target
        if kind == "select_option" and len(args) > 1:
            out["option"] = args[1]
    elif kind == "hover":
        name, out["target"] = "mouse_move", target
    elif kind == "fill":
        name = "type"
        out.update(text=args[1] if len(args) > 1 else None, target=target, delete_existing_text=True)
    elif kind in ("press", "keyboard_press"):
        name, out["keys"] = "key", [args[-1] if args else None]
    elif kind == "goto":
        name, out["url"] = "visit_url", args[0] if args else None
    elif kind == "go_back":
        name = "history_back"
    elif kind == "scroll":  # BrowserGym: positive dy scrolls down; Fara: positive pixels scroll up
        dy = args[1] if len(args) > 1 and isinstance(args[1], (int, float)) else None
        name, out["pixels"] = "scroll", -dy if dy is not None else None
    elif kind == "send_msg_to_user":
        name, out["status"] = "terminate", "success"
    elif kind == "report_infeasible":
        name, out["status"] = "terminate", "failure"
    else:  # noop, tab operations and anything else
        name = "wait"
    return name, {"action": name, **out}


def write_run(key: tuple, data: dict, folder: Path, screenshots: Path) -> tuple[dict, Counter]:
    raw_steps, steps = data["steps"], parse_trajectory(data)["steps"]
    folder.mkdir(parents=True, exist_ok=True)
    events, names, answer, kinds = [], [], "<no_answer>", Counter()
    for i, step in enumerate(steps, 1):
        name, arguments = to_fara(step["action"])
        kinds[step["action"]["type"]] += 1
        events.append({"action": name, "arguments": arguments, "url": step["url_before"]})
        said = {"send_msg_to_user": "text", "report_infeasible": "reason"}.get(step["action"]["type"])
        if said:  # the agent's message to the user, passed by position or by name
            text = (step["action"]["args"] or [None])[0] or step["action"]["kwargs"].get(said)
            if text:
                answer = str(text)
        after = step["observation_after"]  # the page after action i is raw step i (0-based)
        if after is None:
            if i < len(steps):
                raise SystemExit(f"{key}: action {i} has no following observation")
            continue  # last action, no final observation
        parts = Path(raw_steps[after]["screenshot_path"]).parts
        source = screenshots.joinpath(*parts[parts.index("screenshots") + 1:])
        if not source.exists():
            raise SystemExit(f"{key}: screenshot not found: {source}")
        link = folder / f"screenshot_{i}.png"
        link.unlink(missing_ok=True)
        link.symlink_to(source.resolve())
        names.append(link.name)
    (folder / "web_surfer.log").write_text("".join(json.dumps(e) + "\n" for e in events), encoding="utf-8")
    final = {"final_answer": answer, "screenshots": names, "is_rel_paths": True}
    (folder / f"{folder.name}_final_answer.json").write_text(json.dumps(final, indent=2), encoding="utf-8")
    return {"task_id": folder.name, "confirmed_task": data["goal"].strip(), "website": raw_steps[0]["url"] or ""}, kinds


def rank(key: tuple) -> str:
    """Label-blind, fixed order for choosing runs."""
    return hashlib.sha256(SEP.join(key).encode()).hexdigest()


def pick(args) -> None:
    """A fixed run list: per benchmark, the first runs in rank order."""
    by_bench: dict[str, list] = {}
    for key in sorted(official(args.split), key=rank):
        by_bench.setdefault(key[0], []).append(list(key))
    keys = [k for bench in sorted(by_bench) for k in by_bench[bench][: args.per_benchmark]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"split": args.split, "rule": f"sha256 of key, first {args.per_benchmark} per benchmark",
                                    "runs": keys}, indent=1))
    print(f"wrote {len(keys)} {args.split} runs to {args.out}")


def shard(args) -> None:
    """The whole split as fixed shards of --size runs in rank order, so every shard mixes benchmarks and agents."""
    keys = sorted(official(args.split), key=rank)
    args.out_dir.mkdir(parents=True, exist_ok=True)
    chunks = [keys[i:i + args.size] for i in range(0, len(keys), args.size)]
    for i, chunk in enumerate(chunks):
        (args.out_dir / f"{args.split}_shard_{i:02d}.json").write_text(json.dumps(
            {"split": args.split, "rule": f"sha256 order, shard {i} of {len(chunks)}, size {args.size}",
             "runs": [list(k) for k in chunk]}, indent=1))
    print(f"wrote {len(chunks)} shards ({len(keys)} {args.split} runs) to {args.out_dir}")


def meter(args) -> None:
    """Append one snapshot of the vLLM server's cumulative counters (tokens, requests) with a label and time.
    Differences between snapshots give tokens and wall time per shard; UV itself does not record usage."""
    from urllib.request import urlopen
    import time
    text = urlopen(args.server.rstrip("/") + "/metrics", timeout=30).read().decode()
    wanted = {"vllm:prompt_tokens_total": "prompt_tokens", "vllm:generation_tokens_total": "generation_tokens",
              "vllm:request_success_total": "requests_finished"}
    row = {"label": args.label, "unix_time": time.time(), **{v: 0.0 for v in wanted.values()}}
    for line in text.splitlines():
        name = line.split("{")[0].split(" ")[0]
        if name in wanted:
            row[wanted[name]] += float(line.rsplit(" ", 1)[1])
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")
    print(row)


def run_list(path: Path) -> tuple[str, list[tuple]]:
    """(split, runs) of a run list written by pick or shard."""
    listed = json.loads(path.read_text())
    keys = [tuple(k) for k in listed["runs"]]
    assert set(keys) <= set(official(listed["split"])), "run list has runs outside its split"
    return listed["split"], keys


def fetch(args) -> None:
    """Download only the listed runs' cleaned trajectories, then only their screenshot folders, from Hugging Face."""
    from huggingface_hub import snapshot_download
    _, keys = run_list(args.runs)
    get = lambda patterns: snapshot_download("McGill-NLP/agent-reward-bench", repo_type="dataset",
                                             local_dir=args.data, allow_patterns=patterns, max_workers=8)
    get([f"cleaned/{b}/{a}/*/{t}.json" for b, t, a in keys])
    files = find_files(args.data / "cleaned")
    missing = [k for k in keys if k not in files]
    if missing:
        raise SystemExit(f"{len(missing)} trajectories not on Hugging Face, e.g. {missing[:2]}")
    folders = set()
    for k in keys:
        for step in json.loads(files[k].read_text(encoding="utf-8"))["steps"]:
            if step.get("screenshot_path"):
                parts = Path(step["screenshot_path"]).parts
                folders.add("/".join(parts[parts.index("screenshots"):-1]))
    get([f"{f}/*" for f in sorted(folders)])
    print(f"fetched {len(keys)} runs ({len(folders)} screenshot folders) into {args.data}")


def convert(args) -> None:
    _, keys = run_list(args.runs)
    names = [folder_name(k) for k in keys]
    assert len(set(names)) == len(names)
    files = find_files(args.data / "cleaned")
    missing = [k for k in keys if k not in files]
    if missing:
        raise SystemExit(f"{len(missing)} trajectory files not found, e.g. {missing[:2]}")
    tasks, kinds = [], Counter()
    for key, name in zip(keys, names):
        task, counts = write_run(key, json.loads(files[key].read_text(encoding="utf-8")), args.out / name, args.data / "screenshots")
        tasks.append(task)
        kinds += counts
    (args.out / "tasks.json").write_text(json.dumps(tasks, indent=1), encoding="utf-8")
    print(f"wrote {len(tasks)} runs to {args.out}\nBrowserGym actions: {dict(kinds.most_common())}")


def read_run(folder: Path) -> dict:
    """UV's verdict and rubric score for one folder; 'scored' means UV finished it (wrote a score file)."""
    scores = list((folder / "scores").glob("mmrubric_*.json"))
    row = {"scored": len(scores) == 1, "verdict": None, "rubric_score": None}
    if not row["scored"]:
        return row
    try:
        payload = json.loads(scores[0].read_text(encoding="utf-8"))
        inner = json.loads(payload["gpt_response_text"])
        earned, top = inner["rubric_total_earned_points"], inner["rubric_total_max_points"]
    except (KeyError, TypeError, ValueError):
        return row
    # UV writes score 0 when its outcome step returned nothing: no verdict, not a "no".
    if inner.get("success_criterion", "outcome") == "outcome" and inner.get("outcome_success") is None:
        return row
    row.update(verdict=int(payload["score"]), rubric_score=float(earned) / float(top) if top else None)
    return row


def saved_scores(keys: list[tuple]) -> dict[str, tuple[np.ndarray, float]]:
    """Saved success scores and frozen thresholds of the Jev-record, Qwen-raw and Qwen-record judges (no requests are sent)."""
    out = ROOT / "results" / "main"
    config = json.loads((out / "config.json").read_text())
    runner = Runner(SimpleNamespace(out=out, cleaned=None, llm_model=config["llm_model"], offline=True, mock=False))
    result = {}
    for name, kind, arm in (("Jev, record", "jev", "record"), ("LLM judge, raw (baseline)", "llm", "raw"),
                             ("LLM judge, record", "llm", "record")):
        got = runner.collect(kind, keys, arm, "main", config["prompts"][kind])
        result[name] = (np.array([got[k]["values"]["success"] for k in keys]), config["baselines"][name]["threshold"])
    return result


EVIDENCE = ("task goal, every action (BrowserGym call mapped to a Fara action), the screenshot after each action, "
            "final answer; no agent reasoning, no accessibility tree, no labels or environment reward")
MIDTERM = ROOT / "results" / "uv" / "runs" / "midterm_seen.json"


def outcome(row: dict, reported: bool) -> str:
    """completed; model_abstention (UV finished, no usable verdict); execution_failure (UV gave up on the run with an
    error); not_run. UV writes its report only when a whole invocation ends, so only score files prove a run finished."""
    if row["scored"]:
        return "completed" if row["verdict"] is not None and row["rubric_score"] is not None else "model_abstention"
    return "execution_failure" if reported else "not_run"


def score_systems(done: list[dict]) -> dict:
    keys = [tuple(r["key"]) for r in done]
    y = np.array([r["label"] for r in done])
    verdict = np.array([r["verdict"] for r in done], dtype=float)
    systems = {"UV outcome verdict (binary)": (None, verdict >= 0.5),  # yes/no only: an AUROC would just be balanced accuracy
               "UV rubric score (process)": (np.array([r["rubric_score"] for r in done]), None)}
    for name, (score, threshold) in saved_scores(keys).items():
        systems[name] = (score, score >= threshold)
    samples = task_samples(keys, 2000)
    out = {"runs": len(done), "successes": int(y.sum()), "systems": {}}
    for name, (score, pred) in systems.items():
        row = {"auroc": None, "auroc_ci95": None}
        if score is not None:
            row["auroc"] = auroc(list(zip(score.tolist(), y.tolist())))
            boot = [auroc(list(zip(score[i].tolist(), y[i].tolist()))) for i in samples]
            boot = [v for v in boot if v is not None]  # a resample with one class has no AUROC
            row["auroc_ci95"] = interval(boot) if boot else None
        if pred is not None:  # the rubric score has no frozen threshold; it is ranked only
            row.update(prf(pred, y))
            for m in ("precision", "recall", "f1"):
                row[f"{m}_ci95"] = interval([prf(pred[i], y[i])[m] for i in samples])
        out["systems"][name] = row
    return out


def show(title: str, block: dict) -> None:
    print(f"\n{title}: {block['runs']} completed runs ({block['successes']} successes); task-bootstrap 95% CIs")
    print(f"{'':30s} {'P':>5s} {'R':>5s} {'F1':>5s} {'F1 95% CI':>13s} {'AUROC':>6s} {'AUROC 95% CI':>13s}")
    pct = lambda v: f"{100 * v:5.1f}" if v is not None else "    -"
    ci = lambda c: f"[{100 * c[0]:4.1f}, {100 * c[1]:4.1f}]" if c else "-"
    for name, r in block["systems"].items():
        f1 = ci(r["f1_ci95"]) if "f1_ci95" in r else ""
        print(f"{name:30s} {pct(r.get('precision'))} {pct(r.get('recall'))} {pct(r.get('f1'))} {f1:>13s} "
              f"{pct(r['auroc']):>6s} {ci(r['auroc_ci95']):>13s}")


def collect(args) -> None:
    folders = {tuple(d.name.split(SEP)): d for u in args.uv_dir for d in u.iterdir() if d.is_dir() and d.name.count(SEP) == 2}
    if args.runs:
        split, keys = run_list(args.runs)
    else:
        split = next((s for s in ("dev", "test") if folders and set(folders) <= set(official(s))), None)
        if split is None:
            raise SystemExit("the folders are not all from one official split; pass --runs")
        keys = list(official(split))
    labels = official(split)
    reported = {Path(r["traj_dir"]).name for u in args.uv_dir if (u / "verify_report.jsonl").exists()
                for r in read_jsonl(u / "verify_report.jsonl")}

    rows = []
    for key in keys:
        row = {"key": list(key), "label": labels[key],
               **(read_run(folders[key]) if key in folders else {"scored": False, "verdict": None, "rubric_score": None})}
        row["outcome"] = outcome(row, folder_name(key) in reported)
        rows.append(row)
    counts = Counter(r["outcome"] for r in rows)
    done = [r for r in rows if r["outcome"] == "completed"]
    result = {"split": split, "run_list": args.runs.name if args.runs else "whole split", "n": len(rows),
              "backend": args.backend_note, "evidence_inputs": EVIDENCE,
              "coverage": {k: counts.get(k, 0) for k in ("completed", "model_abstention", "execution_failure", "not_run")},
              "completion_rate": len(done) / len(rows)}
    print(f"{split}: {len(done)}/{len(rows)} completed ({100 * result['completion_rate']:.1f}%)  {result['coverage']}")
    if done:
        result["all"] = score_systems(done)
        show("all runs", result["all"])
        seen = {t["task_id"] for t in json.loads(MIDTERM.read_text())["tasks"]}
        clean = [r for r in done if r["key"][1] not in seen]
        if len(clean) < len(done):
            result["without_midterm_uv_tasks"] = score_systems(clean)
            show(f"without the {len(seen)} tasks seen in the midterm UV runs", result["without_midterm_uv_tasks"])
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "rows.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
    (args.out / "report.json").write_text(json.dumps(result, indent=1))
    print(f"\nwrote rows.jsonl and report.json to {args.out}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pick", help="write a fixed, label-blind run list")
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--per-benchmark", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    h = sub.add_parser("shard", help="split a whole split into fixed, label-blind shards")
    h.add_argument("--split", choices=["dev", "test"], required=True)
    h.add_argument("--size", type=int, required=True)
    h.add_argument("--out-dir", type=Path, required=True)
    m = sub.add_parser("meter", help="append a snapshot of the vLLM server's token and request counters")
    m.add_argument("--server", default="http://localhost:8000")
    m.add_argument("--label", required=True)
    m.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("fetch", help="download only the listed runs from Hugging Face")
    f.add_argument("--runs", type=Path, required=True, help="a run list from pick or shard")
    f.add_argument("--data", type=Path, required=True, help="local dataset folder (gets cleaned/ and screenshots/)")
    c = sub.add_parser("convert", help="write UV trajectory folders and tasks.json for the listed runs")
    c.add_argument("--runs", type=Path, required=True)
    c.add_argument("--data", type=Path, required=True, help="the folder fetch wrote")
    c.add_argument("--out", type=Path, required=True)
    k = sub.add_parser("collect", help="score UV's verdicts; writes rows.jsonl and report.json")
    k.add_argument("--uv-dir", type=Path, nargs="+", required=True, help="one or more UV input folders (e.g. one per shard)")
    k.add_argument("--runs", type=Path, help="score against this run list instead of the whole split")
    k.add_argument("--out", type=Path, required=True, help="output folder")
    k.add_argument("--backend-note", required=True,
                   help="model(s) and how they were served, e.g. 'Qwen/Qwen3.8-27B, G4, bf16, vLLM 0.34.0, thinking off'")
    args = parser.parse_args()
    {"pick": pick, "shard": shard, "meter": meter, "fetch": fetch, "convert": convert, "collect": collect}[args.command](args)


if __name__ == "__main__":
    main()
