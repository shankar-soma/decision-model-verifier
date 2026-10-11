"""LLM-based semantic checker, used when no executable check can decide a criterion."""
from checkers.base import BaseChecker, CheckResult, Verdict
from trajectories.schema import StateSnapshot
from verifier.llm_judge.judge import LLMJudge
from verifier.llm_judge.evidence import render_evidence

PROMPT = """You are verifying one requirement of a computer-use agent's task.

The requirement below must hold true for the task to be considered correct.
Decide whether the evidence shows the requirement is satisfied.

Task instruction: {instruction}

Requirement (should be true if the task was done correctly): {criterion}

Evidence:
{evidence}

Answer with exactly one word on the first line:
PASS if the evidence shows the requirement is satisfied,
FAIL if the evidence shows the requirement is violated,
ABSTAIN if the evidence does not say enough to decide.
Then give a one sentence reason on the next line."""


class LLMSemanticChecker(BaseChecker):
    def __init__(self, judge: LLMJudge):
        self.judge = judge

    def check(self, state: StateSnapshot, task_config: dict) -> CheckResult:
        # fall back to deriving evidence from state if not pinned in config
        evidence = task_config.get("evidence") or render_evidence(
            state, task_config.get("tracked_files")
        )
        prompt = PROMPT.format(
            instruction=task_config.get("instruction", ""),
            criterion=task_config["criterion"],
            evidence=evidence,
        )
        response = self.judge.call(prompt)
        return CheckResult(self._parse_verdict(response), response.strip())

    def _parse_verdict(self, response: str) -> Verdict:
        head = response.strip().splitlines()[0].upper()
        if "PASS" in head:
            return Verdict.PASS
        if "FAIL" in head:
            return Verdict.FAIL
        return Verdict.ABSTAIN
