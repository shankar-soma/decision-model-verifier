from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path
import re

TAGS = {k: re.compile(rf'<{k}>\s*(.*?)\s*</{k}>', re.S | re.I) for k in ['success', 'side', 'loop']}


def parse_generic(payload):
    try:
        content = payload['response']['choices'][0]['message']['content']
    except (KeyError, IndexError, TypeError):
        return None
    out = {}
    m = TAGS['success'].search(content)
    if m:
        text = m.group(1).strip().lower()
        if text.startswith(('success', 'unsuccess')):
            out['success'] = text.startswith('success')
    for name in ['side', 'loop']:
        m = TAGS[name].search(content)
        if m and m.group(1).strip().lower() in ('yes', 'no'):
            out[name] = m.group(1).strip().lower() == 'yes'
    return out or None


def parse_status(payload):
    try:
        content = payload['response']['choices'][0]['message']['content']
    except (KeyError, IndexError, TypeError):
        return None
    m = re.search(r'Status:\s*"?(success|failure)"?', content, re.I)
    return None if not m else m.group(1).lower() == 'success'


def parse_reward(payload):
    try:
        content = payload['response']['choices'][0]['message']['content']
    except (KeyError, IndexError, TypeError):
        return None
    m = re.search(r'Reward:\s*(\d)', content)
    return None if not m else int(m.group(1)) >= 4


def parse_functional(payload):
    try:
        return float(payload['trajectory_info']['summary_info']['cum_reward']) >= 1.0
    except (KeyError, TypeError, ValueError):
        return None


SUCCESS_ONLY = {'Rule-based (functional)': ('functional', parse_functional), 'AER-C': ('aer', parse_status),
                'AER-V': ('aerv', parse_status), 'NNetNav': ('nnetnav', parse_reward)}


def _read(path: Path, parser):
    try:
        return parser(json.loads(path.read_text(encoding="utf-8")))
    except Exception:  # an unreadable judgment file counts as no verdict
        return None


def build(judgments: Path, out: Path) -> None:
    folders: dict[str, list] = defaultdict(list)  # judge name -> (benchmark, agent, folder)
    for benchmark in sorted(p for p in judgments.iterdir() if p.is_dir()):
        for experiment in sorted(p for p in benchmark.iterdir() if p.is_dir()):
            for judge in sorted(p for p in experiment.iterdir() if p.is_dir()):
                folders[judge.name].append((benchmark.name, experiment.name.split("_on_")[0], judge))
    out.mkdir(parents=True, exist_ok=True)
    with (out / "judge_predictions_v1.jsonl").open("w", encoding="utf-8") as stream:
        for name, places in sorted(folders.items()):
            sample = next(iter(places[0][2].glob("*.json")), None)
            parsed = _read(sample, parse_generic) if sample else None
            if not parsed or not {"success", "side", "loop"} <= set(parsed):
                continue  # not an LLM judge with the benchmark's tagged format
            for benchmark, agent, folder in places:
                for path in folder.glob("*.json"):
                    row = {"judge": name, "benchmark": benchmark, "model_name": agent, "task_id": path.stem}
                    row.update(_read(path, parse_generic) or {})
                    stream.write(json.dumps(row) + "\n")
    with (out / "success_judges_v1.jsonl").open("w", encoding="utf-8") as stream:
        for name, (folder_name, parser) in SUCCESS_ONLY.items():
            for benchmark, agent, folder in folders.get(folder_name, []):
                for path in folder.glob("*.json"):
                    row = {"name": name, "benchmark": benchmark, "model_name": agent, "task_id": path.stem,
                           "success": _read(path, parser)}
                    stream.write(json.dumps(row) + "\n")
    print("wrote the two verdict files in", out)
