"""Jev requests for the graph verifier: real calls only, cached, under a dollar budget.

Same request and cache format as verifier/runner.py (ids from requests.request_id, one JSON
line per answer), kept in a separate file so graph spend is counted on its own.
"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys

from verifier.data import read_jsonl
from verifier.models import JEV_MODEL, JEV_USD_PER_M, jev_request
from verifier.requests import request_id

WORKERS = 6


class GraphJev:
    def __init__(self, out: Path, budget: float, tokens_per_char: float, token_offset: float, offline: bool = False):
        self.path = out / "jev_responses.jsonl"
        self.cache = {r["id"]: r for r in read_jsonl(self.path)}
        self.budget, self.slope, self.offset, self.offline = budget, tokens_per_char, token_offset, offline

    def spent(self) -> float:
        return sum(r.get("usage", {}).get("input_tokens", 0) for r in self.cache.values()) * JEV_USD_PER_M / 1e6

    def estimate(self, jobs: list[tuple]) -> float:
        """jobs: (key, arm, qset, text, questions)."""
        return sum(self.offset + self.slope * (len(j[3]) + len(json.dumps(j[4]))) for j in jobs) * JEV_USD_PER_M / 1e6

    def collect(self, jobs: list[tuple[tuple, str, str, str, dict]]) -> list[dict]:
        """jobs: (key, arm, qset, text, questions). Returns the saved answers in job order."""
        ids = [request_id(JEV_MODEL, key, arm, qset, questions, text) for key, arm, qset, text, questions in jobs]
        todo = [(i, j) for i, j in zip(ids, jobs) if i not in self.cache]
        if todo:
            if self.offline:
                sys.exit(f"{len(todo)} Jev answers are missing and --offline is set. Nothing was sent.")
            if not os.environ.get("JEV_API"):
                sys.exit("JEV_API is not set. Put it in decision-model-verifier/.env as JEV_API=... (never in chat).")
            cost = self.estimate([j for _, j in todo])
            print(f"  {len(todo)} Jev requests to send ({len(jobs) - len(todo)} cached); estimated ${cost:.3f}, "
                  f"graph spend so far ${self.spent():.3f}, budget ${self.budget:.2f}")
            if self.spent() + cost > self.budget:
                sys.exit(f"Stopping: this would bring graph Jev spend to about ${self.spent() + cost:.2f}, over --jev-budget.")
            failures = 0
            with ThreadPoolExecutor(max_workers=WORKERS) as pool, self.path.open("a", encoding="utf-8") as stream:
                futures = {pool.submit(jev_request, j[3], j[4]): (i, j) for i, j in todo}
                for n, future in enumerate(as_completed(futures), 1):
                    ident, (key, arm, qset, _, _) = futures[future]
                    try:
                        row = {"id": ident, "key": list(key), "arm": arm, "qset": qset, **future.result()}
                    except Exception as error:
                        failures += 1
                        if failures <= 10:
                            est = self.offset + self.slope * (len(futures[future][1][3]) + len(json.dumps(futures[future][1][4])))
                            print(f"  request failed: {'|'.join(key)[:90]} {qset} ~{est:.0f} est. tokens, "
                                  f"{len(futures[future][1][4])} questions: {str(error)[:120]}")
                        if failures >= 10 and failures == n:
                            pool.shutdown(cancel_futures=True)
                            sys.exit("The first 10 requests all failed. Check JEV_API.")
                        continue
                    self.cache[ident] = row
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    if n % 50 == 0:
                        print(f"  {n}/{len(todo)}", flush=True)
            if failures:
                sys.exit(f"{failures} requests failed. Run the same command again; saved answers are kept.")
            print(f"  graph Jev spend now ${self.spent():.3f}")
        return [self.cache[i] for i in ids]
