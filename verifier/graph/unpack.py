"""Unpack the committed graph files that are stored gzipped (GitHub refuses files over 100 MB).

    python -m verifier.graph.unpack

Writes outputs/graph/<name>.jsonl next to each <name>.jsonl.gz. Skips files that are already unpacked.
"""
from __future__ import annotations

import gzip
from pathlib import Path
import shutil

OUT = Path("outputs/graph")


def main() -> None:
    for packed in sorted(OUT.glob("*.jsonl.gz")):
        target = packed.with_suffix("")
        if target.exists():
            print("already unpacked:", target)
            continue
        with gzip.open(packed, "rb") as src, target.open("wb") as dst:
            shutil.copyfileobj(src, dst, 1 << 20)
        print("unpacked:", target)


if __name__ == "__main__":
    main()
