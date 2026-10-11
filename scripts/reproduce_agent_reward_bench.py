"""Reproduces AgentRewardBench's published judge metrics on the downloaded data.

Requires scripts/download_agent_reward_bench.py to have been run first.
Uses the agent-reward-bench repo cloned next to CARVE directly via sys.path,
since its setup.py pulls in browsergym/playwright which fails to build on
Python 3.13 and isn't actually needed for scoring.

Usage: python scripts/reproduce_agent_reward_bench.py
"""
import os
import subprocess
import sys
from pathlib import Path

ARB_REPO = Path(__file__).parent.parent.parent / "agent-reward-bench"
JUDGMENTS_DIR = "C:/arb_data/judgments/"
RESULTS_DIR = "C:/arb_data/artifacts/"

env = {"PYTHONPATH": str(ARB_REPO)}
result = subprocess.run(
    [sys.executable, "scripts/score_judgments.py",
     "--judgments_base_dir", JUDGMENTS_DIR,
     "--results_save_dir", RESULTS_DIR],
    cwd=ARB_REPO,
    env={**os.environ, **env},
)
sys.exit(result.returncode)
