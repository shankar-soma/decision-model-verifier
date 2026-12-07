"""Fetch a split's trajectories in batches, build each graph, check the report's record text, delete the raw file.

Used for test, which does not fit on disk (26.7 GB). Only the graph (~0.1 MB per run) is kept;
raw files can be downloaded again from Hugging Face. Resumable: runs already in graphs_<split>.jsonl
are skipped. Downloaded files are data only: they are parsed as JSON, never executed.
"""
from __future__ import annotations

import json
import os
from pathlib import Path
import re
import sys
import time
from urllib.parse import quote
from urllib.request import urlopen

from verifier.data import ROOT, official, read_jsonl, open_append
from verifier.graph.build import build_graph
from verifier.models import JEV_MODEL
from verifier.questions import PROMPTS
from verifier.records import prepare, render as render_record
from verifier.requests import request_id

REPO = "McGill-NLP/agent-reward-bench"
TREE = f"https://huggingface.co/api/datasets/{REPO}/tree/main/cleaned?recursive=true"
RESOLVE = f"https://huggingface.co/datasets/{REPO}/resolve/main/"


def listing() -> list[dict]:
    files, url = [], TREE
    while url:
        with urlopen(url, timeout=120) as r:
            data = json.load(r)
            link = r.headers.get("Link") or ""
        files += [f for f in data if f.get("type") == "file"]
        m = re.search(r'<([^>]+)>;\s*rel="next"', link)
        url = m.group(1) if m else None
    return files


def _download(path: str, size: int, tmp: Path) -> bytes:
    for attempt in range(4):
        try:
            with urlopen(RESOLVE + quote(path), timeout=300) as r, tmp.open("wb") as w:
                while chunk := r.read(1 << 20):
                    w.write(chunk)
            if tmp.stat().st_size != size:
                raise IOError("size mismatch")
            data = tmp.read_bytes()
            tmp.unlink()
            return data
        except Exception as error:
            print(f"  retry {path[-60:]}: {error}", flush=True)
            time.sleep(5 * (attempt + 1))
    raise RuntimeError(f"download failed: {path}")


def fetch_build(split: str, out: Path, scratch: Path, offline: bool = False) -> None:
    keys = set(official(split))
    built = {r["key"] for r in read_jsonl(out / f"graphs_{split}.jsonl")}
    left = sorted(k for k in keys if "|".join(k) not in built)
    if not left:  # checked locally first, so a finished split needs no listing request
        print(f"{split}: all {len(keys)} graphs already built in {out}")
        return
    if offline:
        sys.exit(f"{len(left)} {split} graphs are not built and --offline is set. Nothing was requested. e.g. {left[:2]}")
    files = {}
    for f in listing():
        p = f["path"].split("/")
        if len(p) == 5 and p[4].endswith(".json") and (p[1], p[4][:-5], p[2]) in keys:
            files[(p[1], p[4][:-5], p[2])] = f
    missing = keys - set(files)
    if missing:
        sys.exit(f"{len(missing)} {split} runs have no file on Hugging Face, e.g. {sorted(missing)[:2]}")
    graphs_path, check_path = out / f"graphs_{split}.jsonl", out / f"record_check_{split}.jsonl"
    done = {r["key"] for r in read_jsonl(graphs_path)}
    saved = {r["id"] for r in read_jsonl(ROOT / "results" / "main" / "jev_responses.jsonl")
             if r.get("arm") == "record" and r.get("qset") == "main"}
    questions = {"success": PROMPTS["neutral_reasoned"]}
    todo = [k for k in sorted(files) if "|".join(k) not in done]
    total = sum(files[k]["size"] for k in todo) / 1e9
    print(f"{split}: {len(keys)} runs, {len(done)} already built, {len(todo)} to fetch ({total:.1f} GB, one file at a time)")
    scratch.mkdir(parents=True, exist_ok=True)
    with open_append(graphs_path) as gs, open_append(check_path) as cs:
        for n, key in enumerate(todo, 1):
            raw = _download(files[key]["path"], files[key]["size"], scratch / "_download.part")
            data = json.loads(raw)
            raw = None
            graph = build_graph(data)
            text = render_record(prepare(data), "record")
            data = None
            match = request_id(JEV_MODEL, key, "record", "main", questions, text) in saved
            gs.write(json.dumps({"key": "|".join(key), **graph}, ensure_ascii=False) + "\n")
            cs.write(json.dumps({"key": "|".join(key), "record_text_matches": match, "record_chars": len(text)}) + "\n")
            gs.flush()
            cs.flush()
            if n % 25 == 0:
                print(f"  {n}/{len(todo)} built", flush=True)
    checks = read_jsonl(check_path)
    print(f"{split}: built {len(read_jsonl(graphs_path))} graphs; record texts matching the report's saved requests: "
          f"{sum(c['record_text_matches'] for c in checks)} of {len(checks)}")
