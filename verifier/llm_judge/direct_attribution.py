"""Baseline for RQ1: ask an LLM directly which action caused a failure, no replay."""
import re
from trajectories.schema import Action
from verifier.llm_judge.judge import LLMJudge

PROMPT = """A computer-use agent executed the following trajectory to complete a task,
but something went wrong.

Task instruction: {instruction}

Actions taken, in order:
{action_list}

Problem observed: {problem}

Which single action index most likely caused this problem? Answer with just the index number."""


class DirectAttributionBaseline:
    def __init__(self, judge: LLMJudge):
        self.judge = judge

    def attribute(self, instruction: str, actions: list[Action], problem: str) -> int | None:
        action_list = "\n".join(f"[{i}] {a.type} {a.params}" for i, a in enumerate(actions))
        prompt = PROMPT.format(instruction=instruction, action_list=action_list, problem=problem)
        response = self.judge.call(prompt)
        return self._parse_index(response, len(actions))

    def _parse_index(self, response: str, n: int) -> int | None:
        match = re.search(r"\d+", response)
        if not match:
            return None
        idx = int(match.group())
        return idx if 0 <= idx < n else None
