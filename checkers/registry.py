from checkers.file_checkers import (
    FileExistsChecker,
    FileAbsentChecker,
    FileUnmodifiedChecker,
    FileContentEqualsChecker,
)
from checkers.process_checkers import ProcessExitCodeChecker

CHECKER_REGISTRY = {
    "file_exists": FileExistsChecker,
    "file_absent": FileAbsentChecker,
    "file_unmodified": FileUnmodifiedChecker,
    "file_content_equals": FileContentEqualsChecker,
    "process_exit_code": ProcessExitCodeChecker,
}
