from dataclasses import dataclass, field
from typing import Any
from enum import Enum


# OSWorld / OSWorld-V2 GUI action types (exact strings from desktop_env/actions.py)
class OSWorldActionType(str, Enum):
    MOVE_TO = "MOVE_TO"
    CLICK = "CLICK"
    MOUSE_DOWN = "MOUSE_DOWN"
    MOUSE_UP = "MOUSE_UP"
    RIGHT_CLICK = "RIGHT_CLICK"
    DOUBLE_CLICK = "DOUBLE_CLICK"
    DRAG_TO = "DRAG_TO"
    SCROLL = "SCROLL"
    TYPING = "TYPING"
    PRESS = "PRESS"
    KEY_DOWN = "KEY_DOWN"
    KEY_UP = "KEY_UP"
    HOTKEY = "HOTKEY"
    WAIT = "WAIT"
    FAIL = "FAIL"
    DONE = "DONE"
    EXECUTE = "EXECUTE"  # V2 only: run a shell command directly


# Local controlled environment semantic action types
class LocalActionType(str, Enum):
    FILE_WRITE = "file_write"
    FILE_DELETE = "file_delete"
    FILE_RENAME = "file_rename"
    FILE_COPY = "file_copy"
    DB_EXECUTE = "db_execute"
    SPREADSHEET_EDIT = "spreadsheet_edit"
    SHELL = "shell"


# AgentRewardBench uses BrowserGym free-form action strings (no fixed enum).
# Common examples: click('bid'), fill('bid', 'text'), goto('url'), scroll(x, y),
# select_option('bid', 'value'), hover('bid'), press('key'), go_back(), go_forward()


@dataclass
class Action:
    # For OSWorld: use OSWorldActionType value. For local: LocalActionType value.
    # For AgentRewardBench: raw browsergym string e.g. "click('bid123')"
    type: str
    params: dict[str, Any] = field(default_factory=dict)
    index: int = 0
    # which environment this action belongs to
    source: str = "local"  # "local" | "osworld" | "osworld_v2" | "agentrewardbench"
    # raw model response that produced this action (optional)
    raw_response: str = ""


@dataclass
class StateSnapshot:
    # file path -> md5 hex digest
    files: dict[str, str] = field(default_factory=dict)
    # "db_path::table_name" -> list of row dicts
    db_tables: dict[str, list[dict]] = field(default_factory=dict)
    # screenshot path (OSWorld/browser environments)
    screenshot_path: str = ""
    # accessibility tree text (AgentRewardBench)
    axtree: str = ""
    # label -> {returncode, stdout, stderr} for SHELL actions
    exec_results: dict[str, dict] = field(default_factory=dict)


@dataclass
class Step:
    action: Action
    state_before: StateSnapshot
    state_after: StateSnapshot
    # reward from environment (OSWorld uses 0.0-1.0 float)
    reward: float = 0.0


@dataclass
class Trajectory:
    task_id: str
    instruction: str
    source: str  # "local" | "osworld" | "osworld_v2" | "agentrewardbench"
    initial_state: StateSnapshot = field(default_factory=StateSnapshot)
    steps: list[Step] = field(default_factory=list)
    final_state: StateSnapshot = field(default_factory=StateSnapshot)
    # metadata from the source benchmark
    metadata: dict[str, Any] = field(default_factory=dict)
