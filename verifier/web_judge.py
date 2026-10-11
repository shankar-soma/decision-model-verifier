"""Judges whether a web agent trajectory succeeded, using goal + final axtree + actions.

Mirrors the axtree-only ("noscreen") judge configs in AgentRewardBench, so results
are comparable: text evidence only, no screenshot.
"""
from trajectories.schema import Trajectory
from verifier.llm_judge.judge import LLMJudge

PROMPT = """You are verifying whether a web agent trajectory achieved its goal.

Goal: {goal}

Actions taken, in order:
{actions}

Final page URL: {url}

Final accessibility tree:
{axtree}

Did the agent successfully achieve the goal? Answer with exactly one word on the
first line: SUCCESS or FAILURE. Then give a one sentence reason on the next line."""


class WebTrajectorySuccessJudge:
    def __init__(self, judge: LLMJudge):
        self.judge = judge

    def verify(self, trajectory: Trajectory) -> str:
        last_step = trajectory.steps[-1]
        actions = "\n".join(
            f"[{s.action.index}] {s.action.type}" for s in trajectory.steps
        )
        prompt = PROMPT.format(
            goal=trajectory.instruction,
            actions=actions,
            url=last_step.action.params.get("url", ""),
            axtree=last_step.state_after.axtree[:6000],
        )
        response = self.judge.call(prompt, max_tokens=128)
        return self._parse(response)

    def _parse(self, response: str) -> str:
        head = response.strip().splitlines()[0].upper()
        if "SUCCESS" in head:
            return "success"
        if "FAILURE" in head:
            return "failure"
        return "unsure"


class CascadeWebJudge:
    """cum_reward first, since BrowserGym environments compute it from the
    task's own ground-truth evaluator. Falls back to the LLM judge only when
    cum_reward is missing, matching the SAGE-style cascade pattern."""

    def __init__(self, judge: LLMJudge):
        self.llm_judge = WebTrajectorySuccessJudge(judge)

    def verify(self, trajectory: Trajectory) -> tuple[str, bool]:
        cum_reward = trajectory.metadata.get("cum_reward")
        if cum_reward is not None:
            return ("success" if cum_reward > 0.5 else "failure"), False
        return self.llm_judge.verify(trajectory), True
