from abc import ABC, abstractmethod
from dataclasses import dataclass
from enum import Enum
from trajectories.schema import StateSnapshot


class Verdict(str, Enum):
    PASS = "pass"
    FAIL = "fail"
    ABSTAIN = "abstain"


@dataclass
class CheckResult:
    verdict: Verdict
    reason: str = ""


class BaseChecker(ABC):
    @abstractmethod
    def check(self, state: StateSnapshot, task_config: dict) -> CheckResult:
        ...
