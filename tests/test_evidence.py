from trajectories.schema import StateSnapshot
from verifier.llm_judge.evidence import render_evidence


def test_renders_existing_and_missing_files():
    state = StateSnapshot(files={"final.txt": "abcd1234"})
    text = render_evidence(state, tracked_files=["final.txt", "notes.txt"])
    assert "final.txt: exists" in text
    assert "notes.txt: does not exist" in text


def test_renders_exec_results():
    state = StateSnapshot(exec_results={"run_py": {"returncode": 1, "stdout": "", "stderr": "SyntaxError"}})
    text = render_evidence(state)
    assert "run_py" in text
    assert "exit code 1" in text
    assert "SyntaxError" in text


def test_empty_state_has_placeholder():
    text = render_evidence(StateSnapshot())
    assert text == "no evidence recorded"
