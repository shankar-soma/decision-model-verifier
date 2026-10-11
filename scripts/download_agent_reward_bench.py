"""Downloads cleaned trajectories and precomputed judgments from AgentRewardBench,
scoped to one benchmark, skipping screenshots (we use axtree-based text evidence).

Data goes to C:\\arb_data, not inside the repo, because AgentRewardBench's nested
benchmark/agent/exp_name/file.json paths exceed Windows' 260-char MAX_PATH when
combined with a deeply nested project path.

Usage: python scripts/download_agent_reward_bench.py [benchmark]
"""
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

BENCHMARK = sys.argv[1] if len(sys.argv) > 1 else "assistantbench"
OUT_DIR = Path("C:/arb_data")

path = snapshot_download(
    repo_id="McGill-NLP/agent-reward-bench",
    repo_type="dataset",
    local_dir=str(OUT_DIR),
    allow_patterns=[f"cleaned/{BENCHMARK}/*", f"judgments/{BENCHMARK}/*", "data/*"],
    max_workers=16,
)
print(f"downloaded to {path}")
