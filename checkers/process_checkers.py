from checkers.base import BaseChecker, CheckResult, Verdict
from trajectories.schema import StateSnapshot


class ProcessExitCodeChecker(BaseChecker):
    """Checks the exit code recorded for a SHELL action's label."""

    def check(self, state: StateSnapshot, task_config: dict) -> CheckResult:
        label = task_config["label"]
        result = state.exec_results.get(label)
        if result is None:
            return CheckResult(Verdict.FAIL, f"no execution recorded for {label}")

        code = result["returncode"]
        if task_config.get("expect_nonzero"):
            ok = code != 0
        else:
            ok = code == task_config.get("expected_code", 0)

        if ok:
            return CheckResult(Verdict.PASS, f"{label} exit code {code} as expected")
        return CheckResult(Verdict.FAIL, f"{label} exit code {code} unexpected")
