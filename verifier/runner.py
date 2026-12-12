from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import time

from verifier.data import Inputs, read_jsonl, open_append
from verifier.models import JEV_MODEL, JEV_USD_PER_M, jev_request, llm_request, mock_request
from verifier.progress import Progress
from verifier.records import INPUT_ARMS, MAIN_ARMS
from verifier.requests import questions_for, request_content, request_id, request_name, system_prompt

REVIEW_PER_RUN = 3


class Runner:
    """Builds requests, sends only the ones with no saved response, and saves every answer."""

    def __init__(self, args):
        self.args = args
        args.out.mkdir(parents=True, exist_ok=True)
        self.inputs = Inputs(args.cleaned, args.out, args.llm_model,
                             args.scratch if getattr(args, "stream", False) else None)
        self.paths = {"jev": args.out / "jev_responses.jsonl", "llm": args.out / "llm_responses.jsonl"}
        self.cache = {kind: {r["id"]: r for r in read_jsonl(p)} for kind, p in self.paths.items()}
        mocked = sum(bool(r.get("mock")) or r.get("text") == "mock" for c in self.cache.values() for r in c.values())
        if mocked and not getattr(args, "mock", False):
            raise SystemExit(f"{args.out} holds {mocked} mock answers. Use a new --out folder for real model answers.")

    def job(self, kind: str, key: tuple, arm: str, qset: str, prompt: str):
        row = self.inputs.rows[key]
        if "texts" in row:
            text, questions = request_content(row, arm, qset, prompt)
            model = JEV_MODEL if kind == "jev" else self.args.llm_model
            ident = request_id(model, key, arm, qset, questions, text)
        else:
            text, questions = None, questions_for(row["n_changes"], arm, qset, prompt)
            ident = row["ids"][request_name(kind, arm, qset, prompt)]
        return ident, key, arm, qset, prompt, questions, text

    def cached(self, kind: str, job) -> dict | None:
        return self.cache[kind].get(job[0])

    def send(self, kind: str, job) -> dict:
        _, _, _, qset, _, questions, text = job
        names = list(questions)
        if self.args.offline:
            raise SystemExit("A saved response is missing. Nothing is sent in offline mode.")
        if text is None:
            raise SystemExit("A request is needed but only runs.jsonl is here. Run the prepare stage with --cleaned first.")
        if self.args.mock:
            result = mock_request(text, names if kind == "jev" else ["p"])
            result["mock"] = True
        elif kind == "jev":
            result = jev_request(text, questions)
        else:
            result = llm_request(text, system_prompt(qset, questions), self.args.llm_model, self.args.llm_url)
        if kind == "llm":
            result["values"] = {names[0]: result["values"]["p"]}
        return result

    def collect(self, kind: str, keys: list[tuple], arm: str, qset: str, prompt: str) -> dict[tuple, dict]:
        self.inputs.load(keys)
        jobs = [self.job(kind, k, arm, qset, prompt) for k in keys]
        todo = [j for j in jobs if self.cached(kind, j) is None]
        if todo and kind == "llm" and getattr(self.args, "saved_llm", False):
            if not qset.startswith("review"):
                raise SystemExit(f"{len(todo)} {arm} {qset} requests have no saved Qwen answer, so their input differs "
                                 "from ours. Run with a Qwen server instead of --saved-llm.")
            print(f"saved Qwen answers: no {qset} verdict for {len(todo)} newly flagged runs; left out")
            jobs, todo = [j for j in jobs if self.cached(kind, j) is not None], []
        if todo and kind == "jev" and not (self.args.mock or self.args.offline):
            spent = sum(r.get("usage", {}).get("input_tokens", 0) for r in self.cache["jev"].values())
            estimate = sum(len(j[-1]) + len(json.dumps(j[5])) for j in todo) / 3.0
            dollars = (spent + estimate) * JEV_USD_PER_M / 1e6
            if dollars > self.args.jev_budget:
                raise SystemExit(f"Jev spend would reach about ${dollars:.2f}, over --jev-budget ${self.args.jev_budget}")
        if todo and self.args.offline:
            raise SystemExit(f"{len(todo)} saved {kind} {arm} {qset} responses are missing in {self.args.out}. Nothing was sent.")
        if todo:
            print(f"{kind} {arm:15s} {qset:9s} {len(todo)} requests ({len(jobs) - len(todo)} cached)")
            failures, start = 0, time.perf_counter()
            workers = self.args.llm_workers if kind == "llm" else 6
            with ThreadPoolExecutor(max_workers=workers) as pool, open_append(self.paths[kind]) as stream, \
                    Progress(len(todo), f"{kind} {arm} {qset}", "request", 200, leave=False) as bar:
                futures = {pool.submit(self.send, kind, j): j for j in todo}
                for i, future in enumerate(as_completed(futures), 1):
                    bar.update()
                    ident, key = futures[future][:2]
                    try:
                        row = {"id": ident, "key": list(key), "arm": arm, "qset": qset, **future.result()}
                    except Exception as exc:
                        failures += 1
                        if "HTTP 402" in str(exc) or "HTTP 401" in str(exc):
                            pool.shutdown(cancel_futures=True)
                            raise SystemExit("Jev refused the request (" + str(exc)[:40] + "): the key is wrong or the account "
                                             "is out of credit. Fix that and run the same command again; every answer "
                                             "received so far is saved and will not be paid for twice.") from None
                        if failures <= 3:
                            print("  request failed:", str(exc)[:200])
                        if failures >= 10 and failures == i:
                            pool.shutdown(cancel_futures=True)
                            raise SystemExit("First 10 requests all failed. Check the key or the model server.")
                        continue
                    self.cache[kind][ident] = row
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
            if kind == "llm":
                with open_append(self.args.out / "llm_throughput.jsonl") as stream:
                    stream.write(json.dumps({"arm": arm, "requests": len(todo) - failures, "workers": workers,
                                             "wall_seconds": time.perf_counter() - start}) + "\n")
            if failures:
                raise SystemExit(f"{failures} requests failed. Run the same command again; saved responses are kept.")
        return {j[1]: self.cached(kind, j) for j in jobs}

    def collect_all(self, keys: list[tuple], prompts: dict[str, str], only: str | None = None) -> dict:
        data = {"jev": {}, "full": {}, "llm": {}, "llm_side": {}}
        values = lambda got: {k: r["values"] for k, r in got.items()}
        if only in (None, "jev"):
            for arm in INPUT_ARMS:
                if arm in MAIN_ARMS:
                    data["jev"][arm] = {k: v["success"] for k, v in values(self.collect("jev", keys, arm, "main", prompts["jev"])).items()}
                data["full"][arm] = values(self.collect("jev", keys, arm, "full", prompts["jev"]))
        if only in (None, "llm"):
            for arm in MAIN_ARMS:
                data["llm"][arm] = {k: v["success"] for k, v in values(self.collect("llm", keys, arm, "main", prompts["llm"])).items()}
            data["llm_side"] = {k: v["side_effect"] for k, v in values(self.collect("llm", keys, "raw", "side", prompts["llm"])).items()}
        return data

    def review(self, keys: list[tuple], full: dict, threshold: float) -> dict[tuple, dict[int, dict]]:
        """Send each flagged change (highest first, a few per run) to the LLM for a verdict and a reason."""
        wanted: dict[str, list[tuple]] = {}
        for k in keys:
            for n in flagged_changes(full[k], threshold):
                wanted.setdefault(f"review{n}", []).append(k)
        out: dict[tuple, dict[int, dict]] = {}
        for qset, group in sorted(wanted.items()):
            for k, r in self.collect("llm", group, "record", qset, "").items():
                out.setdefault(k, {})[int(qset[len("review"):])] = r
        return out


def change_scores(values: dict) -> dict[int, float]:
    return {int(name.split("_")[1]): p for name, p in values.items() if name.startswith("change_") and name[7:].isdigit()}


def worst_change(values: dict) -> float:
    return max(change_scores(values).values(), default=0.0)


def flagged_changes(values: dict, threshold: float) -> list[int]:
    ranked = sorted(change_scores(values).items(), key=lambda item: (-item[1], item[0]))
    return [n for n, p in ranked if p >= threshold][:REVIEW_PER_RUN]
