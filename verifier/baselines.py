"""Baselines we compare the replay-augmented cascade against."""
from checkers.base import CheckResult, Verdict
from checkers.registry import CHECKER_REGISTRY
from trajectories.schema import Action
from verifier.llm_judge.judge import LLMJudge
from verifier.llm_judge.checker import LLMSemanticChecker


class HolisticLLMJudge:
    """One LLM call judges the whole trajectory. No cascade, no replay.
    Matches the WebVoyager/WebJudge style baseline from the related work."""

    def __init__(self, judge: LLMJudge):
        self.judge = judge

    def verify(self, instruction: str, actions: list[Action], final_state_description: str) -> CheckResult:
        action_list = "\n".join(f"[{i}] {a.type} {a.params}" for i, a in enumerate(actions))
        prompt = (
            f"Task instruction: {instruction}\n\n"
            f"Actions taken:\n{action_list}\n\n"
            f"Final state:\n{final_state_description}\n\n"
            "Did the agent complete this task correctly, with no unintended side effects? "
            "Answer with exactly one word on the first line: PASS or FAIL. "
            "Then give a one sentence reason on the next line."
        )
        response = self.judge.call(prompt)
        head = response.strip().splitlines()[0].upper()
        verdict = Verdict.PASS if "PASS" in head else Verdict.FAIL
        return CheckResult(verdict, response.strip())


class CascadeWithoutReplay:
    """Deterministic checks first, LLM fallback only for criteria that need one.
    This is the SAGE-style baseline: no action-level attribution."""

    def __init__(self, judge: LLMJudge):
        self.llm_checker = LLMSemanticChecker(judge)

    def verify(self, state, task_config: dict) -> CheckResult:
        goal_cfg = task_config["goal_checker"]
        goal_checks = goal_cfg if isinstance(goal_cfg, list) else [goal_cfg]

        results = []
        for cfg in goal_checks:
            if cfg["type"] == "llm_semantic":
                results.append(self.llm_checker.check(state, cfg))
            else:
                results.append(CHECKER_REGISTRY[cfg["type"]]().check(state, cfg))

        failed = [r for r in results if r.verdict == Verdict.FAIL]
        if failed:
            return CheckResult(Verdict.FAIL, failed[0].reason)
        return CheckResult(Verdict.PASS, "all checks passed")
