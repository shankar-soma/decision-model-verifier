"""Fetch a split's trajectories one file at a time and keep only the agent's reasoning per step.

Writes outputs/graph/reasoning_<split>.jsonl: {"key", "reasoning": {"<raw step position>": text}}.
Positions match graph edge "step" (verifier/trajectory.py keeps the raw position). The graphs themselves
are not rebuilt. Raw files are parsed as JSON only and deleted right away. Resumable.

    python -m verifier.graph.fetch_reasoning <split> [scratch folder, default: the system temp folder]
"""
from __future__ import annotations

import json
import sys
import tempfile
from pathlib import Path

from verifier.data import official, read_jsonl, open_append
from verifier.graph.fetch import _download, listing


def fetch_reasoning(split: str, out: Path, scratch: Path) -> None:
    keys = set(official(split))
    files = {}
    for f in listing():
        p = f["path"].split("/")
        if len(p) == 5 and p[4].endswith(".json") and (p[1], p[4][:-5], p[2]) in keys:
            files[(p[1], p[4][:-5], p[2])] = f
    if keys - set(files):
        sys.exit(f"{len(keys - set(files))} {split} runs have no file on Hugging Face")
    path = out / f"reasoning_{split}.jsonl"
    done = {r["key"] for r in read_jsonl(path)} if path.exists() else set()
    todo = [k for k in sorted(files) if "|".join(k) not in done]
    print(f"{split}: {len(todo)} files to fetch ({sum(files[k]['size'] for k in todo) / 1e9:.2f} GB, one at a time)", flush=True)
    scratch.mkdir(parents=True, exist_ok=True)
    with open_append(path) as w:
        for n, key in enumerate(todo, 1):
            data = json.loads(_download(files[key]["path"], files[key]["size"], scratch / "_download.part"))
            reasoning = {str(i): str(s.get("reasoning") or "") for i, s in enumerate(data["steps"]) if s.get("action") is not None}
            w.write(json.dumps({"key": "|".join(key), "reasoning": reasoning}, ensure_ascii=False) + "\n")
            w.flush()
            data = None
            if n % 25 == 0:
                print(f"  {n}/{len(todo)}", flush=True)
    print(f"{split}: {len(read_jsonl(path))} runs with reasoning saved to {path}")


if __name__ == "__main__":
    if len(sys.argv) not in (2, 3):
        sys.exit("usage: python -m verifier.graph.fetch_reasoning <split> [scratch folder]")
    scratch = Path(sys.argv[2]) if len(sys.argv) == 3 else Path(tempfile.gettempdir()) / "arb_tmp"
    fetch_reasoning(sys.argv[1], Path("outputs/graph"), scratch)
