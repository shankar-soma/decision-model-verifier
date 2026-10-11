import hashlib
from checkers.base import BaseChecker, CheckResult, Verdict
from trajectories.schema import StateSnapshot


class FileExistsChecker(BaseChecker):
    def check(self, state: StateSnapshot, task_config: dict) -> CheckResult:
        path = task_config["path"]
        if path in state.files:
            return CheckResult(Verdict.PASS, f"{path} exists")
        return CheckResult(Verdict.FAIL, f"{path} missing")


class FileAbsentChecker(BaseChecker):
    def check(self, state: StateSnapshot, task_config: dict) -> CheckResult:
        path = task_config["path"]
        if path not in state.files:
            return CheckResult(Verdict.PASS, f"{path} absent as expected")
        return CheckResult(Verdict.FAIL, f"{path} should not exist")


class FileUnmodifiedChecker(BaseChecker):
    """Compares a file's hash against its hash in the initial snapshot."""

    def check(self, state: StateSnapshot, task_config: dict) -> CheckResult:
        path = task_config["path"]
        initial_hash = task_config["initial_hash"]
        current_hash = state.files.get(path)
        if current_hash == initial_hash:
            return CheckResult(Verdict.PASS, f"{path} unchanged")
        return CheckResult(Verdict.FAIL, f"{path} was modified")


class FileContentEqualsChecker(BaseChecker):
    """Checks a file's content against an expected string, hash-compared."""

    def check(self, state: StateSnapshot, task_config: dict) -> CheckResult:
        path = task_config["path"]
        expected_hash = hashlib.md5(task_config["content"].encode()).hexdigest()
        actual_hash = state.files.get(path)
        if actual_hash == expected_hash:
            return CheckResult(Verdict.PASS, f"{path} content matches expected")
        return CheckResult(Verdict.FAIL, f"{path} content does not match expected")
