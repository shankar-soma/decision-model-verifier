"""Renders a StateSnapshot into text an LLM judge can read as evidence."""
from trajectories.schema import StateSnapshot


def render_evidence(state: StateSnapshot, tracked_files: list[str] | None = None) -> str:
    lines = []

    for path, file_hash in state.files.items():
        lines.append(f"- file {path}: exists (hash {file_hash[:8]})")

    for path in tracked_files or []:
        if path not in state.files:
            lines.append(f"- file {path}: does not exist")

    for table, rows in state.db_tables.items():
        lines.append(f"- table {table}: {len(rows)} row(s): {rows}")

    for label, result in state.exec_results.items():
        lines.append(
            f"- process '{label}': exit code {result['returncode']}, "
            f"stderr: {result['stderr'][:200]!r}"
        )

    if state.axtree:
        lines.append(f"- accessibility tree:\n{state.axtree}")

    return "\n".join(lines) if lines else "no evidence recorded"
