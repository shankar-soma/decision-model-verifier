from checkers.base import Verdict
from trajectories.schema import Action, StateSnapshot
from verifier.llm_judge.checker import LLMSemanticChecker
from verifier.llm_judge.direct_attribution import DirectAttributionBaseline
from verifier.baselines import HolisticLLMJudge, CascadeWithoutReplay


class FakeJudge:
    def __init__(self, response: str):
        self.response = response
        self.last_prompt = None

    def call(self, prompt: str, **kwargs) -> str:
        self.last_prompt = prompt
        return self.response


def test_semantic_checker_parses_pass():
    judge = FakeJudge("PASS\nthe chart title matches")
    checker = LLMSemanticChecker(judge)
    result = checker.check(StateSnapshot(), {"criterion": "chart title is correct"})
    assert result.verdict == Verdict.PASS


def test_semantic_checker_parses_fail():
    judge = FakeJudge("FAIL\nthe value is wrong")
    checker = LLMSemanticChecker(judge)
    result = checker.check(StateSnapshot(), {"criterion": "value is correct"})
    assert result.verdict == Verdict.FAIL


def test_semantic_checker_unparseable_response_abstains():
    judge = FakeJudge("I'm not sure about this one")
    checker = LLMSemanticChecker(judge)
    result = checker.check(StateSnapshot(), {"criterion": "anything"})
    assert result.verdict == Verdict.ABSTAIN


def test_direct_attribution_parses_index():
    judge = FakeJudge("action [1] deleted the file, so the answer is 1")
    baseline = DirectAttributionBaseline(judge)
    actions = [Action(type="rename", params={}), Action(type="delete", params={})]
    idx = baseline.attribute("rename report.txt", actions, "notes.txt was deleted")
    assert idx == 1


def test_direct_attribution_out_of_range_returns_none():
    judge = FakeJudge("5")
    baseline = DirectAttributionBaseline(judge)
    actions = [Action(type="rename", params={})]
    idx = baseline.attribute("rename report.txt", actions, "notes.txt was deleted")
    assert idx is None


def test_holistic_judge_fail():
    judge = FakeJudge("FAIL\nside effect detected")
    baseline = HolisticLLMJudge(judge)
    result = baseline.verify("rename file", [], "notes.txt is missing")
    assert result.verdict == Verdict.FAIL


def test_cascade_without_replay_uses_deterministic_check_when_available():
    judge = FakeJudge("PASS\nnot needed")
    cascade = CascadeWithoutReplay(judge)
    state = StateSnapshot(files={"final.txt": "abc123"})
    task_config = {"goal_checker": [{"type": "file_exists", "path": "final.txt"}]}
    result = cascade.verify(state, task_config)
    assert result.verdict == Verdict.PASS
    assert judge.last_prompt is None  # LLM never called, deterministic check decided it


def test_cascade_without_replay_falls_back_to_llm():
    judge = FakeJudge("FAIL\nchart does not match")
    cascade = CascadeWithoutReplay(judge)
    state = StateSnapshot()
    task_config = {"goal_checker": [{"type": "llm_semantic", "criterion": "chart matches deck style"}]}
    result = cascade.verify(state, task_config)
    assert result.verdict == Verdict.FAIL
    assert judge.last_prompt is not None
