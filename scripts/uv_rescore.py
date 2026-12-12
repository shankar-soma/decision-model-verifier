"""Recompute the Universal Verifier test table from the saved per-run verdicts."""
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from verifier.data import read_jsonl  # noqa: E402
from verifier.uv import MIDTERM, score_systems, show  # noqa: E402

done = [r for r in read_jsonl(ROOT / "results" / "uv" / "test" / "rows.jsonl") if r["outcome"] == "completed"]
seen = {t["task_id"] for t in json.loads(MIDTERM.read_text(encoding="utf-8"))["tasks"]}
show("all", score_systems(done))
show("without_midterm_uv_tasks", score_systems([r for r in done if r["key"][1] not in seen]))
