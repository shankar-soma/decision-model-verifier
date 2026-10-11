"""Runs the deterministic replay suite and writes an evidence bundle to data/.

Runs without any LLM or credentials: replay-only results. For the full bundle
including the three LLM baselines, pass a judge instance (see notebooks/run_local_judge.ipynb).

Usage: python scripts/run_baseline_suite.py
"""
import sys
import json
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

from verifier.evidence_bundle import run_suite

bundle = run_suite(judge=None)

out_path = Path(__file__).parent.parent / "data" / "evidence_bundle.json"
out_path.parent.mkdir(parents=True, exist_ok=True)
out_path.write_text(json.dumps(bundle, indent=2))

print(f"wrote {out_path}\n")
for case in bundle["cases"]:
    print(f"{case['case_id']}: replay_accuracy={case['replay_accuracy']:.2f} "
          f"labels={case['replay_labels']} time={case['replay_time_s']:.4f}s")
