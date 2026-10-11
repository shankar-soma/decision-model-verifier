"""Local controlled environment: file and SQLite tasks with clean resets."""
import hashlib
import shutil
import sqlite3
import subprocess
from pathlib import Path
from trajectories.schema import Action, LocalActionType, StateSnapshot


class LocalEnvironment:
    def __init__(self, work_dir: Path, fixture_dir: Path):
        self.work_dir = Path(work_dir)
        self.fixture_dir = Path(fixture_dir)
        self._exec_results: dict[str, dict] = {}

    def reset(self, task_config: dict) -> None:
        if self.work_dir.exists():
            shutil.rmtree(self.work_dir)
        self.work_dir.mkdir(parents=True)
        self._exec_results = {}
        for fixture in task_config.get("fixtures", []):
            src = self.fixture_dir / fixture["src"]
            dst = self.work_dir / fixture["dst"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

    def execute(self, action: Action) -> None:
        if action.type == LocalActionType.FILE_WRITE:
            path = self.work_dir / action.params["path"]
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(action.params["content"])

        elif action.type == LocalActionType.FILE_DELETE:
            path = self.work_dir / action.params["path"]
            if path.exists():
                path.unlink()

        elif action.type == LocalActionType.FILE_RENAME:
            src = self.work_dir / action.params["src"]
            dst = self.work_dir / action.params["dst"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            src.rename(dst)

        elif action.type == LocalActionType.FILE_COPY:
            src = self.work_dir / action.params["src"]
            dst = self.work_dir / action.params["dst"]
            dst.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(src, dst)

        elif action.type == LocalActionType.DB_EXECUTE:
            db = self.work_dir / action.params["db"]
            with sqlite3.connect(db) as conn:
                conn.execute(action.params["sql"], action.params.get("sql_params", []))

        elif action.type == LocalActionType.SPREADSHEET_EDIT:
            self._edit_spreadsheet(action.params)

        elif action.type == LocalActionType.SHELL:
            label = action.params.get("label", "last_run")
            result = subprocess.run(
                action.params["cmd"],
                cwd=self.work_dir,
                capture_output=True,
                text=True,
                timeout=action.params.get("timeout", 10),
            )
            self._exec_results[label] = {
                "returncode": result.returncode,
                "stdout": result.stdout,
                "stderr": result.stderr,
            }

        else:
            raise ValueError(f"unsupported local action type: {action.type}")

    def _edit_spreadsheet(self, params: dict) -> None:
        from openpyxl import load_workbook
        path = self.work_dir / params["path"]
        wb = load_workbook(path)
        ws = wb[params["sheet"]] if params.get("sheet") else wb.active
        ws[params["cell"]] = params["value"]
        wb.save(path)

    def snapshot(self, file_paths: list[str], db_tables: list[tuple[str, str]] | None = None) -> StateSnapshot:
        files = {}
        for p in file_paths:
            full = self.work_dir / p
            if full.exists():
                files[p] = hashlib.md5(full.read_bytes()).hexdigest()

        db_rows = {}
        for db_path, table in (db_tables or []):
            full_db = self.work_dir / db_path
            if full_db.exists():
                with sqlite3.connect(full_db) as conn:
                    conn.row_factory = sqlite3.Row
                    rows = conn.execute(f"SELECT * FROM {table}").fetchall()
                    db_rows[f"{db_path}::{table}"] = [dict(r) for r in rows]

        return StateSnapshot(files=files, db_tables=db_rows, exec_results=dict(self._exec_results))
