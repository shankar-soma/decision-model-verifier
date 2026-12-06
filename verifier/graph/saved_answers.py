"""Jev answers handed from the script that asked them to the scripts that reuse them.

The graph Jev cache (jev_responses.jsonl) is append-only: when a request's text changes (for example after the
2026-12-05 per-goal requirements fix), the old answers stay in it. Reading the cache by qset name would mix old and
new answers. Instead, the asking script (side_eval, render_eval) collects its answers by exact request id and saves
them here; the reusing scripts read only these files and stop if a run is missing.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

OUT = Path("outputs/graph")
SIDE_C1 = OUT / "side_c1_answers.json"      # written by side_eval: run key -> wording-1 need/harm/visit answers
RENDER = OUT / "render_answers.json"        # written by render_eval: variant -> run key -> success/checklist answers


def save(path: Path, answers: dict, writer: str) -> None:
    path.write_text(json.dumps({"writer": writer, "answers": answers}, indent=0), encoding="utf-8")
    print(f"  saved the collected answers to {path}")


def load(path: Path, keys, writer: str, variant: str | None = None) -> dict[tuple, dict]:
    """Answers for every run key in `keys` (tuples); stops if the file or any run is missing."""
    if not path.exists():
        sys.exit(f"{path} is missing: run python -m verifier.graph.{writer} first (it saves the answers it collected)")
    answers = json.loads(path.read_text(encoding="utf-8"))["answers"]
    if variant is not None:
        answers = answers[variant]
    missing = [k for k in keys if "|".join(k) not in answers]
    if missing:
        sys.exit(f"{len(missing)} runs have no saved answers in {path} (e.g. {'|'.join(missing[0])}); "
                 f"run python -m verifier.graph.{writer} again")
    return {k: answers["|".join(k)] for k in keys}
