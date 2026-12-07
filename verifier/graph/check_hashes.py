"""Check rebuilt graphs against the ones our results used.

    python -m verifier.graph.check_hashes [dev|test ...]

The graphs keep page text, so they are not committed; rebuild them with `python -m verifier graph-build --split dev
--cleaned <folder>` or `python -m verifier graph-fetch-build --split test`. The build is deterministic, so every
rebuilt graph should carry the hash recorded in outputs/graph/graph_hashes.json. Exits 1 on any difference.
"""
from __future__ import annotations

import json
from pathlib import Path
import sys

OUT = Path("outputs/graph")


def check(split: str, expected: dict[str, str]) -> bool:
    path = OUT / f"graphs_{split}.jsonl"
    if not path.exists():
        print(f"{split}: {path} not built yet")
        return False
    built = {}
    for line in path.open(encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            built[row["key"]] = row["hash"]
    missing = sorted(set(expected) - set(built))
    extra = sorted(set(built) - set(expected))
    differ = sorted(k for k in set(expected) & set(built) if built[k] != expected[k])
    ok = not (missing or extra or differ)
    print(f"{split}: {len(expected)} expected, {len(built)} built, {len(missing)} missing, {len(extra)} unexpected, "
          f"{len(differ)} different" + ("" if ok else f" e.g. {(missing or extra or differ)[:2]}"))
    return ok


def main() -> None:
    expected = json.loads((OUT / "graph_hashes.json").read_text(encoding="utf-8"))
    splits = sys.argv[1:] or ["dev", "test"]
    results = [check(split, expected[split]) for split in splits]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
