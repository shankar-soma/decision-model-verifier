"""Cost of the Universal Verifier test run on the matched Qwen backend, from the saved vLLM meter snapshots. Free.

The counting rule is the one in results/uv/FREEZE.md: sum each reported shard's meter snapshots, from its start to its
end, with shard 00 counted from its first start (runs that were in progress when UV was stopped were rerun). Shards
00-07, 12 (our copy) and 13 ran in one session (usage.jsonl), 08-09 in a teammate's G4 session (usage_08_09.jsonl) and
10-11 on a teammate's A100 (usage_10_11_12.jsonl). The one retry of shard 09 (in usage.jsonl) is counted too. The
teammate's copy of shard 12 is not reported, so it is not counted. The meter counts every request to the server, and
nothing but UV used it during the shards. Seconds are wall time between snapshots, summed over sessions.

The dollar figure prices the tokens at the Qwen3.8-27B list price used for the cost frontier
(verifier/graph/pareto.py, PRICE), so it is comparable with that figure. The GPT-5.2 reference is UV with GPT-5.2 on the 3
dev runs of results/uv/runs/dev_reference.json, metered in results/uv/reference/usage.jsonl.

Usage (from the repository root):
  python scripts/uv_cost.py
Writes results/uv/test/cost.json and .txt.
"""
from __future__ import annotations

import json
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
UV = ROOT / "results" / "uv"
RUNS = 1106
QWEN_PRICE = (0.06, 1.96)  # USD per million input / output tokens, as in verifier/graph/pareto.py
KEYS = ("prompt_tokens", "generation_tokens", "requests_finished", "unix_time")


def read(name: str) -> list[dict]:
    return [json.loads(line) for line in (UV / "test" / name).read_text().splitlines() if line.strip()]


def span(rows: list[dict], shard: int, first_start: bool = False) -> dict[str, float]:
    starts = [r for r in rows if r["label"] == f"test_shard_{shard:02d} start"]
    ends = [r for r in rows if r["label"] == f"test_shard_{shard:02d} end"]
    start = starts[0] if first_start else starts[-1]
    return {k: ends[-1][k] - start[k] for k in KEYS}


def main() -> None:
    ours, g4, a100 = read("usage.jsonl"), read("usage_08_09.jsonl"), read("usage_10_11_12.jsonl")
    parts = {"00": span(ours, 0, first_start=True)}
    for shard in (1, 2, 3, 4, 5, 6, 7, 12, 13):
        parts[f"{shard:02d}"] = span(ours, shard)
    parts["09 retry"] = span(ours, 9)
    parts["08"], parts["09"] = span(g4, 8), span(g4, 9)
    parts["10"], parts["11"] = span(a100, 10), span(a100, 11)
    total = {k: sum(p[k] for p in parts.values()) for k in KEYS}
    usd = (total["prompt_tokens"] * QWEN_PRICE[0] + total["generation_tokens"] * QWEN_PRICE[1]) / 1e6
    ref = [json.loads(line) for line in (UV / "reference" / "usage.jsonl").read_text().splitlines() if line.strip()]
    result = {
        "note": "UV on Qwen3.8-27B, all 1,106 test runs; meter snapshots summed per reported shard (FREEZE.md rule)",
        "shards": {k: {kk: round(v) for kk, v in p.items()} for k, p in sorted(parts.items())},
        "total": {k: round(v) for k, v in total.items()},
        "per_run": {
            "input_tokens": total["prompt_tokens"] / RUNS,
            "output_tokens": total["generation_tokens"] / RUNS,
            "requests": total["requests_finished"] / RUNS,
            "wall_seconds": total["unix_time"] / RUNS,
        },
        "wall_hours": total["unix_time"] / 3600,
        "usd_per_1000_at_qwen_list_price": usd / RUNS * 1000,
        "qwen_price_usd_per_m": QWEN_PRICE,
        "gpt52_reference": {
            "runs": 3,
            "requests": len(ref),
            "usd": sum(r["usd"] for r in ref),
            "input_tokens": sum(r["prompt_tokens"] for r in ref),
            "output_tokens": sum(r["completion_tokens"] for r in ref),
        },
    }
    out = UV / "test" / "cost.json"
    out.write_text(json.dumps(result, indent=1) + "\n")
    pr = result["per_run"]
    lines = [
        f"UV test run (1,106 runs): {result['total']['prompt_tokens']:,} input and "
        f"{result['total']['generation_tokens']:,} output tokens, {result['total']['requests_finished']:,} requests",
        f"per run: {pr['input_tokens']:,.0f} input, {pr['output_tokens']:,.0f} output tokens, "
        f"{pr['requests']:.1f} requests, {pr['wall_seconds']:.1f} s wall time",
        f"wall time summed over sessions: {result['wall_hours']:.1f} h",
        f"at the Qwen list price ${QWEN_PRICE[0]} / ${QWEN_PRICE[1]} per M tokens: "
        f"${result['usd_per_1000_at_qwen_list_price']:.2f} per 1,000 runs",
        f"GPT-5.2 reference (3 dev runs): {result['gpt52_reference']['requests']} requests, "
        f"${result['gpt52_reference']['usd']:.2f}",
    ]
    (UV / "test" / "cost.txt").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
