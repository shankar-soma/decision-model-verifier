"""Microsoft's Universal Verifier (MMRubricAgent in ../fara) as a baseline on AgentRewardBench.

convert: write one UV trajectory folder per run (web_surfer.log, screenshot_{i}.png, final answer) and an om2w task file.
  UV gets the same evidence rules as our judges: goal, actions, pages, final answer, never the agent's reasoning
  (the dataset has it; we leave it out on purpose). screenshot_{i} is the page after action i; the start page is not sent.
collect: read UV's verdicts back, one row per run, and score them next to the saved Jev-record and Qwen-raw judges.

  python -m verifier.uv pick    --split dev --per-benchmark 2 --out results/uv/runs/dev_pilot.json
  python -m verifier.uv fetch   --split dev --runs results/uv/runs/dev_pilot.json --data $D
  python -m verifier.uv convert --split dev --runs results/uv/runs/dev_pilot.json --out $UV/dev \
      --cleaned $D/cleaned --screenshots $D/screenshots
  python ../fara/webeval/scripts/verify_trajectories.py --input $UV/dev --task-data $UV/dev/tasks.json \
      --task-data-format om2w --eval-config results/uv/endpoint/qwen.json \
      --judge-model Qwen/Qwen3.8-27B --o4mini-model Qwen/Qwen3.8-27B --processes 4
  python -m verifier.uv collect --uv-dir $UV/dev --runs results/uv/runs/dev_pilot.json --out $UV/dev_rows.jsonl \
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
        if step["action"]["type"] == "send_msg_to_user" and step["action"]["args"]:
            answer = str(step["action"]["args"][0])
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


def pick(args) -> None:
    """A fixed run list: per benchmark, the runs with the smallest SHA-256 of their key. Labels are never read."""
    rank = lambda k: hashlib.sha256(SEP.join(k).encode()).hexdigest()
    by_bench: dict[str, list] = {}
    for key in sorted(official(args.split), key=rank):
        by_bench.setdefault(key[0], []).append(list(key))
    keys = [k for bench in sorted(by_bench) for k in by_bench[bench][: args.per_benchmark]]
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps({"split": args.split, "rule": f"sha256 of key, first {args.per_benchmark} per benchmark",
                                    "runs": keys}, indent=1))
    print(f"wrote {len(keys)} {args.split} runs to {args.out}")


def run_list(args) -> list[tuple]:
    if args.runs:
        listed = json.loads(args.runs.read_text())
        assert listed["split"] == args.split, (listed["split"], args.split)
        keys = [tuple(k) for k in listed["runs"]]
        assert set(keys) <= set(official(args.split)), "run list has runs outside the split"
        return keys
    return sorted(official(args.split))[: args.limit]


def fetch(args) -> None:
    """Download only the listed runs' cleaned trajectories, then only their screenshot folders, from Hugging Face."""
    from huggingface_hub import snapshot_download
    keys = run_list(args)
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
    keys = run_list(args)
    names = [folder_name(k) for k in keys]
    assert len(set(names)) == len(names)
    files = find_files(args.cleaned)
    missing = [k for k in keys if k not in files]
    if missing:
        raise SystemExit(f"{len(missing)} trajectory files not found, e.g. {missing[:2]}")
    tasks, kinds = [], Counter()
    for key, name in zip(keys, names):
        task, counts = write_run(key, json.loads(files[key].read_text(encoding="utf-8")), args.out / name, args.screenshots)
        tasks.append(task)
        kinds += counts
    (args.out / "tasks.json").write_text(json.dumps(tasks, indent=1), encoding="utf-8")
    print(f"wrote {len(tasks)} runs to {args.out}\nBrowserGym actions: {dict(kinds.most_common())}")


def read_run(folder: Path) -> dict:
    """UV's verdict and rubric score for one folder. 'abstained': UV finished and wrote a score file but gave no
    readable outcome; that is a model abstention, not an execution failure."""
    none = {"verdict": None, "rubric_score": None}
    scores = list((folder / "scores").glob("mmrubric_*.json"))
    if len(scores) != 1:
        return {**none, "abstained": False}
    try:
        payload = json.loads(scores[0].read_text(encoding="utf-8"))
        inner = json.loads(payload["gpt_response_text"])
        earned, top = inner["rubric_total_earned_points"], inner["rubric_total_max_points"]
        # UV writes score 0 when its outcome step returned nothing; count that as an abstention, not as a "no".
        if inner.get("success_criterion", "outcome") == "outcome" and inner.get("outcome_success") is None:
            return {**none, "abstained": True}
        return {"verdict": int(payload["score"]), "rubric_score": float(earned) / float(top) if top else None,
                "abstained": False}
    except (KeyError, TypeError, ValueError):
        return {**none, "abstained": True}


def saved_scores(keys: list[tuple]) -> dict[str, tuple[np.ndarray, float]]:
    """Saved success scores and frozen thresholds of the Jev-record and Qwen-raw judges (no requests are sent)."""
    out = ROOT / "results" / "main"
    config = json.loads((out / "config.json").read_text())
    runner = Runner(SimpleNamespace(out=out, cleaned=None, llm_model=config["llm_model"], offline=True, mock=False))
    result = {}
    for name, kind, arm in (("Jev, record", "jev", "record"), ("LLM judge, raw (baseline)", "llm", "raw")):
        got = runner.collect(kind, keys, arm, "main", config["prompts"][kind])
        result[name] = (np.array([got[k]["values"]["success"] for k in keys]), config["baselines"][name]["threshold"])
    return result


EVIDENCE = ("task goal, every action (BrowserGym call mapped to a Fara action), the screenshot after each action, "
            "final answer; no agent reasoning, no accessibility tree, no labels or environment reward")
MIDTERM = ROOT / "results" / "uv" / "runs" / "midterm_seen.json"


def outcome(row: dict) -> str:
    if row["status"] == "missing":
        return "not_run"
    if row["verdict"] is not None and row["rubric_score"] is not None and row["status"] in ("ok", "cached"):
        return "completed"
    return "model_abstention" if row["abstained"] else "execution_failure"


def score_systems(done: list[dict]) -> dict:
    keys = [tuple(r["key"]) for r in done]
    y = np.array([r["label"] for r in done])
    verdict = np.array([r["verdict"] for r in done], dtype=float)
    systems = {"UV outcome verdict (binary)": (verdict, verdict >= 0.5),
               "UV rubric score (process)": (np.array([r["rubric_score"] for r in done]), None)}
    for name, (score, threshold) in saved_scores(keys).items():
        systems[name] = (score, score >= threshold)
    samples = task_samples(keys, 2000)
    out = {"runs": len(done), "successes": int(y.sum()), "systems": {}}
    for name, (score, pred) in systems.items():
        row = {"auroc": auroc(list(zip(score.tolist(), y.tolist())))}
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
    folders = {tuple(d.name.split(SEP)): d for d in args.uv_dir.iterdir() if d.is_dir() and d.name.count(SEP) == 2}
    split = next((s for s in ("dev", "test") if folders and set(folders) <= set(official(s))), None)
    if split is None:
        raise SystemExit(f"the folders in {args.uv_dir} are not all from one official split")
    labels = official(split)
    if args.runs:  # score against the run list (e.g. the pilot), not the whole split
        args.split = split
        labels = {k: labels[k] for k in run_list(args)}
    status = {Path(r["traj_dir"]).name: r["status"] for r in read_jsonl(args.uv_dir / "verify_report.jsonl")}  # last row wins

    rows = []
    for key, label in labels.items():
        row = {"key": list(key), "label": label, "status": status.get(folder_name(key), "missing")}
        row.update(read_run(folders[key]) if key in folders else {"verdict": None, "rubric_score": None, "abstained": False})
        row["outcome"] = outcome(row)
        rows.append(row)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")

    endpoint = json.loads(args.endpoint.read_text())["CHAT_COMPLETION_KWARGS_JSON"]
    counts = Counter(r["outcome"] for r in rows)
    done = [r for r in rows if r["outcome"] == "completed"]
    result = {"split": split, "run_list": str(args.runs) if args.runs else "whole split", "n": len(rows),
              "backend": {"model": endpoint["model"], "base_url": endpoint["base_url"], "note": args.backend_note},
              "evidence_inputs": EVIDENCE,
              "coverage": {k: counts.get(k, 0) for k in ("completed", "model_abstention", "execution_failure", "not_run")},
              "completion_rate": len(done) / len(rows), "uv_status": dict(Counter(r["status"] for r in rows).most_common())}
    print(f"{split}: {len(done)}/{len(rows)} completed ({100 * result['completion_rate']:.1f}%)  {result['coverage']}")
    if done:
        result["all"] = score_systems(done)
        show("all runs", result["all"])
        seen = {t["task_id"] for t in json.loads(MIDTERM.read_text())["tasks"]}
        clean = [r for r in done if r["key"][1] not in seen]
        if len(clean) < len(done):
            result["without_midterm_uv_tasks"] = score_systems(clean)
            show(f"without the {len(seen)} tasks seen in the midterm UV runs", result["without_midterm_uv_tasks"])
    name = f"{split}_report.json" if not args.runs else f"{split}_{args.runs.stem}_report.json"
    path = ROOT / "results" / "uv" / name
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(result, indent=1))
    print("\nwrote", args.out, "and", path)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    p = sub.add_parser("pick", help="write a fixed, label-blind run list")
    p.add_argument("--split", choices=["dev", "test"], required=True)
    p.add_argument("--per-benchmark", type=int, required=True)
    p.add_argument("--out", type=Path, required=True)
    f = sub.add_parser("fetch", help="download only the listed runs from Hugging Face")
    f.add_argument("--split", choices=["dev", "test"], required=True)
    f.add_argument("--runs", type=Path)
    f.add_argument("--limit", type=int)
    f.add_argument("--data", type=Path, required=True, help="local dataset folder (gets cleaned/ and screenshots/)")
    c = sub.add_parser("convert")
    c.add_argument("--split", choices=["dev", "test"], required=True)
    c.add_argument("--out", type=Path, required=True)
    c.add_argument("--runs", type=Path, help="a run list from pick (instead of --limit)")
    c.add_argument("--limit", type=int)
    c.add_argument("--cleaned", type=Path, required=True, help="cleaned AgentRewardBench trajectories")
    c.add_argument("--screenshots", type=Path, required=True, help="the dataset's screenshots/ folder")
    k = sub.add_parser("collect")
    k.add_argument("--uv-dir", type=Path, required=True)
    k.add_argument("--out", type=Path, required=True)
    k.add_argument("--runs", type=Path, help="score against this run list instead of the whole split")
    k.add_argument("--limit", type=int)
    k.add_argument("--endpoint", type=Path, default=ROOT / "results" / "uv" / "endpoint" / "qwen.json")
    k.add_argument("--backend-note", required=True,
                   help="GPU, precision, vLLM version and server flags, e.g. 'G4, bf16, vLLM 0.34.0, thinking off'")
    args = parser.parse_args()
    {"pick": pick, "fetch": fetch, "convert": convert, "collect": collect}[args.command](args)


if __name__ == "__main__":
    main()
