"""Progress display: a bar with rate and time left on a terminal, one line every `every` steps in a log file."""
from __future__ import annotations

import os
import sys
import time


def interactive() -> bool:
    forced = os.environ.get("VERIFIER_PROGRESS")
    return forced == "1" if forced in ("0", "1") else sys.stderr.isatty()


class Progress:
    def __init__(self, total: int, label: str, unit: str = "run", every: int = 100, leave: bool = True):
        self.total, self.label, self.every, self.done, self.start = total, label, every, 0, time.time()
        self.bar = None
        if interactive():
            try:
                from tqdm import tqdm
                self.bar = tqdm(total=total, desc=label, unit=unit, file=sys.stderr, dynamic_ncols=True,
                                smoothing=0.05, leave=leave)
            except ImportError:
                pass

    def update(self, n: int = 1) -> None:
        self.done += n
        if self.bar is not None:
            self.bar.update(n)
        elif self.done // self.every != (self.done - n) // self.every:
            minutes = (time.time() - self.start) / 60
            print(f"  {self.label}: {self.done}/{self.total} ({minutes:.0f} min)", flush=True)

    def close(self) -> None:
        if self.bar is not None:
            self.bar.close()

    def __enter__(self) -> "Progress":
        return self

    def __exit__(self, *exc) -> None:
        self.close()
