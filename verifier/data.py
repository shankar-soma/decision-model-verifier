from __future__ import annotations

from collections import defaultdict
import csv
import json
import math
import os
from pathlib import Path
import time

from verifier.changes import describe, listed
from verifier.models import JEV_MODEL
from verifier.progress import Progress
from verifier.questions import PROMPTS
from verifier.records import DEFAULT_BUDGET, INPUT_ARMS, MAIN_ARMS, prepare, render, short_url
from verifier.requests import request_content, request_id, request_name

ROOT = Path(__file__).resolve().parents[1]


def read_jsonl(path: Path) -> list[dict]:
    rows, bad = [], []
    if path.exists():
        for number, line in enumerate(path.read_bytes().decode("utf-8", errors="replace").splitlines(), 1):
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                bad.append(number)
    if bad:
        print(f"WARNING: {path} has {len(bad)} unreadable line(s) (line {', '.join(map(str, bad[:5]))}); they were skipped")
    return rows


def repair_tail(path: Path) -> None:
    """Make a JSONL file safe to append to."""
    path = Path(path)
    if not path.exists() or path.stat().st_size == 0:
        return
    with path.open("rb+") as stream:
        size = stream.seek(0, 2)
        stream.seek(size - 1)
        if stream.read(1) == b"\n":
            return
        start = size
        while start > 0:
            step = min(1 << 16, start)
            stream.seek(start - step)
            cut = stream.read(step).rfind(b"\n")
            if cut >= 0:
                start = start - step + cut + 1
                break
            start -= step
        stream.seek(start)
        tail = stream.read()
        try:
            json.loads(tail.decode("utf-8"))
            stream.seek(0, 2)
            stream.write(b"\n")
        except (UnicodeDecodeError, json.JSONDecodeError):
            stream.truncate(start)
            print(f"WARNING: {path}: removed a cut-off last line ({len(tail)} bytes at byte {start}); it will be asked again")


def open_append(path: Path):
    """Open a JSONL file for appending, after repairing a cut-off last line (see repair_tail)."""
    repair_tail(path)
    return Path(path).open("a", encoding="utf-8")


def official(split: str, column: str = "trajectory_success") -> dict[tuple, int]:
    """(benchmark, task_id, agent) -> primary annotator's label, for 'dev' or 'test'. Unsure labels are left out."""
    values = {"trajectory_success": ("Successful", "Unsuccessful"), "trajectory_side_effect": ("Yes", "No"),
              "trajectory_looping": ("Yes", "No")}[column]
    with (ROOT / "data" / "official_splits.csv").open(encoding="utf-8-sig") as stream:
        part = {r["task_id"]: r["split"] for r in csv.DictReader(stream)}
    primary: dict[tuple, str] = {}
    with (ROOT / "data" / "annotations.csv").open(encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            primary.setdefault((r["benchmark"], r["task_id"], r["model_name"]), r[column])
    out = {k: int(v == values[0]) for k, v in sorted(primary.items())
           if v in values and part[k[1].replace(".resized", "").replace(".improved", "")] == split}
    if column != "trajectory_success":
        out = {k: v for k, v in out.items() if k in official(split)}
    return out


def load_votes(cache_dir: Path) -> dict[tuple, dict[str, bool]]:
    votes: dict[tuple, dict[str, bool]] = defaultdict(dict)
    for filename, name_field in (("judge_predictions_v1.jsonl", "judge"), ("success_judges_v1.jsonl", "name")):
        for line in (cache_dir / filename).read_text(encoding="utf-8").splitlines():
            row = json.loads(line) if line.strip() else {}
            if row.get("success") is None:
                continue
            votes[(row["benchmark"], row["task_id"], row["model_name"])][row[name_field]] = bool(row["success"])
    return votes


def long_path(path: Path) -> Path:
    """Many benchmark paths pass Windows' 260-character limit; this prefix lifts it. Elsewhere nothing changes."""
    if os.name != "nt" or str(path).startswith("\\\\?\\"):
        return Path(path)
    return Path("\\\\?\\" + str(Path(path).resolve()))


def find_files(cleaned: Path) -> dict[tuple[str, str, str], Path]:
    """Layout: cleaned/<benchmark>/<agent>/<experiment>/<task_id>.json"""
    return {(p.parts[-4], p.stem, p.parts[-3]): p for p in long_path(cleaned).glob("*/*/*/*.json")}


CHANGE_FEATURES = ("changes", "no_visible_change", "error_messages", "repeated", "values_entered")
OTHER_FEATURES = ("revisits", "max_state_visits", "repeated_ngrams", "steps", "has_answer", "says_infeasible")


def rule_features(prepared: dict) -> dict[str, float]:
    changes = prepared["changes"]
    steps = prepared["normalized"]["steps"]
    types = [s["action"]["type"] for s in steps]
    loops = prepared["loops"]
    values = {"changes": sum(len(c["steps"]) for c in changes),
              "no_visible_change": sum(len(c["steps"]) for c in changes if not c["visible"]),
              "error_messages": sum(len(c["steps"]) for c in changes if c["error_message"]),
              "repeated": sum(bool(c.get("same_as")) or len(c["steps"]) > 1 for c in changes),
              "values_entered": sum(len(c["entered"]) for c in changes),
              "revisits": loops["revisits"], "max_state_visits": loops["max_state_visits"],
              "repeated_ngrams": loops["repeated_ngrams"], "steps": len(steps)}
    out = {k: math.log1p(v) for k, v in values.items()}
    out["has_answer"] = float(any(t in ("send_msg_to_user", "final_answer") for t in types))
    out["says_infeasible"] = float("report_infeasible" in types)
    return out


def build_row(key: tuple, trajectory: dict) -> dict:
    prepared = prepare(trajectory)
    texts = {arm: render(prepared, arm, DEFAULT_BUDGET) for arm in INPUT_ARMS}
    changes = [describe(c, n, short_url) for n, c in enumerate(listed(prepared["changes"]), 1)]
    head = texts["record"].split("\n\n## ")[0]
    return {"key": list(key), "texts": texts, "features": rule_features(prepared), "head": head, "changes": changes}


def summarize(row: dict, llm_model: str) -> dict:
    """The publishable part of a row: features, sizes and the id of every request that can be made about the run."""
    key, count = tuple(row["key"]), len(row["changes"])
    wanted = [(kind, arm, "main", p) for kind in ("jev", "llm") for arm in MAIN_ARMS for p in PROMPTS]
    wanted += [("jev", arm, "full", p) for arm in INPUT_ARMS for p in PROMPTS]
    wanted += [("llm", arm, "side", "") for arm in MAIN_ARMS]
    wanted += [("llm", "record", f"{qset}{n}", "") for qset in ("review", "change") for n in range(1, count + 1)]
    ids = {}
    for kind, arm, qset, prompt in wanted:
        text, questions = request_content(row, arm, qset, prompt)
        ids[request_name(kind, arm, qset, prompt)] = request_id(JEV_MODEL if kind == "jev" else llm_model,
                                                                key, arm, qset, questions, text)
    return {"key": row["key"], "features": row["features"], "n_changes": count,
            "chars": {arm: len(text) for arm, text in row["texts"].items()},
            "prepare_seconds": row["prepare_seconds"], "ids": ids}


class Inputs:
    """One row per run, built once from the trajectory file."""

    def __init__(self, cleaned: Path | None, out: Path, llm_model: str, scratch: Path | None = None):
        """scratch: if set, a run with no local file is fetched from Hugging Face into this folder, one at a time."""
        self.cleaned, self.llm_model, self.scratch = cleaned, llm_model, scratch
        self.path, self.summary = out / "inputs.jsonl", out / "runs.jsonl"
        source = self.path if self.path.exists() else self.summary
        self.rows: dict[tuple, dict] = {tuple(row["key"]): row for row in read_jsonl(source)}

    def load(self, keys: list[tuple]) -> dict[tuple, dict]:
        todo = [k for k in keys if k not in self.rows]
        if todo:
            self._prepare(todo)
        return {k: self.rows[k] for k in keys}

    def _prepare(self, todo: list[tuple]) -> None:
        if self.cleaned is None and self.scratch is None:
            raise SystemExit(f"{len(todo)} runs are not prepared yet. Run the prepare stage with --cleaned or --stream.")
        files = find_files(self.cleaned) if self.cleaned is not None else {}
        missing = [k for k in todo if k not in files]
        if missing and self.scratch is None:
            raise SystemExit(f"{len(missing)} trajectory files not found, e.g. {missing[:2]}")
        if missing:
            read_remote = remote_reader(missing, self.scratch)
        with open_append(self.path) as stream, open_append(self.summary) as summary, Progress(len(todo), "preparing inputs") as bar:
            for key in todo:
                content = files[key].read_bytes() if key in files else read_remote(key)
                start = time.perf_counter()
                row = build_row(key, json.loads(content.decode("utf-8")))
                row["prepare_seconds"] = time.perf_counter() - start
                content = None
                self.rows[key] = row
                stream.write(json.dumps(row) + "\n")
                summary.write(json.dumps(summarize(row, self.llm_model)) + "\n")
                bar.update()


def remote_reader(keys: list[tuple], scratch: Path):
    """A function that returns one run's trajectory file from Hugging Face, keeping nothing on disk."""
    from verifier.graph import fetch
    wanted = set(keys)
    files = {}
    for entry in fetch.listing():
        part = entry["path"].split("/")
        if len(part) == 5 and part[4].endswith(".json") and (part[1], part[4][:-5], part[2]) in wanted:
            files[(part[1], part[4][:-5], part[2])] = entry
    if wanted - set(files):
        raise SystemExit(f"{len(wanted - set(files))} runs have no file on Hugging Face, e.g. {sorted(wanted - set(files))[:2]}")
    total = sum(f["size"] for f in files.values()) / 1e9
    print(f"fetching {len(files)} trajectories from Hugging Face ({total:.1f} GB in total, one file at a time)", flush=True)
    scratch.mkdir(parents=True, exist_ok=True)
    return lambda key: fetch._download(files[key]["path"], files[key]["size"], scratch / "_download.part")
