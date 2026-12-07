"""Visual facts from screenshots, as text, for the v2 render (exploratory; dev first).

For each run, every distinct page state (L0 id, first occurrence) has its screenshot streamed from Hugging Face,
sent once to a GPT vision model with a fixed form, and deleted. Only the model's short text answers are kept, in
outputs/graph/vision_<split>.jsonl. Task input images (VisualWebArena goals that carry an image url) are described
the same way into outputs/graph/vision_task_images.jsonl.

The form is descriptive and task-agnostic on purpose: the model describes what is visible and never judges the run.
Its answers are model descriptions, not labels; the render marks them as not verified.

    python -m verifier.graph.vision pages dev --dry          # count and price, no calls
    python -m verifier.graph.vision pages dev --usd-cap 3     # run
    python -m verifier.graph.vision task-images dev --usd-cap 1
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
import re
import sys
import threading
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import Request, urlopen

from verifier.data import open_append
from verifier.graph.requirements import OPENAI_URL
from verifier.models import load_env

OUT = Path("outputs/graph")
RESOLVE = "https://huggingface.co/datasets/McGill-NLP/agent-reward-bench/resolve/main/"
MODEL = "gpt-6-luna"  # chosen by the user, 2026-12-06
# USD per 1M tokens (in, out). Same list price the cost section uses for GPT-6 Luna.
PRICE_IN, PRICE_OUT = 0.10, 0.50

FIELDS = ["page", "main_images", "messages", "popup", "counters", "text_in_images"]
PAGE_PROMPT = """You describe a screenshot of a web page so that someone who cannot see it knows what is visible.
Describe only what is visible. Do not guess what the user wanted and do not judge anything.
Answer in JSON with exactly these keys (each a short string; write "none" when nothing applies):
- "page": what kind of page this is and what it mainly shows (at most 20 words)
- "main_images": what the main photos or images show: item, colour, distinctive features (at most 30 words)
- "messages": visible banners, alerts, success or error messages, quoted when short
- "popup": an open dialog, popup, dropdown or menu and what it shows
- "counters": visible counts or badges, e.g. cart items, notifications, number of results
- "text_in_images": text that appears inside images, charts or canvases (not normal page text)"""
TASK_PROMPT = """You describe an image that a user attached to a web task, so that someone who cannot see it can use it.
Describe only what is visible. Answer in JSON with exactly these keys (short strings; "none" when nothing applies):
- "what": the main subject (item, person, scene) in at most 15 words
- "details": colour, shape, material, brand or logo, and other distinguishing features, at most 40 words
- "text": any text visible in the image"""

_lock = threading.Lock()


def _post(body: dict) -> dict:
    data = json.dumps(body).encode()
    for attempt in range(5):
        try:
            req = Request(f"{OPENAI_URL}/chat/completions", data=data, method="POST",
                          headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"})
            with urlopen(req, timeout=180) as r:
                return json.load(r)
        except HTTPError as error:
            detail = json.loads(error.read().decode() or "{}").get("error", {})
            if error.code in (429, 500, 502, 503, 504) and attempt < 4:
                time.sleep(2 ** attempt * 3)
                continue
            raise RuntimeError(f"OpenAI HTTP {error.code}: {detail.get('code')} {(detail.get('message') or '')[:200]}") from None
        except (URLError, TimeoutError):
            if attempt < 4:
                time.sleep(2 ** attempt * 3)
                continue
            raise
    raise RuntimeError("OpenAI retry limit reached")


def describe(image: bytes, mime: str, prompt: str, keys: list[str]) -> tuple[dict, dict]:
    url = f"data:{mime};base64," + base64.b64encode(image).decode()
    body = {"model": MODEL, "response_format": {"type": "json_object"},
            "messages": [{"role": "system", "content": prompt},
                         {"role": "user", "content": [{"type": "image_url", "image_url": {"url": url}}]}]}
    reply = _post(body)
    try:
        raw = json.loads(reply["choices"][0]["message"]["content"])
    except (KeyError, IndexError, TypeError, json.JSONDecodeError):
        raw = {}
    facts = {k: str(raw.get(k, "none")).strip()[:300] for k in keys}
    return facts, reply.get("usage", {})


def fetch(url: str) -> bytes:
    for attempt in range(4):
        try:
            with urlopen(url, timeout=120) as r:
                return r.read()
        except Exception:  # noqa: BLE001 - network retry
            if attempt == 3:
                raise
            time.sleep(5 * (attempt + 1))
    raise RuntimeError("unreachable")


def cost(usage: dict) -> float:
    return (usage.get("prompt_tokens", 0) * PRICE_IN + usage.get("completion_tokens", 0) * PRICE_OUT) / 1e6


def spent(paths: list[Path]) -> float:
    total = 0.0
    for p in paths:
        if p.exists():
            for l in p.open(encoding="utf-8"):
                try:
                    total += cost(json.loads(l).get("usage", {}))
                except json.JSONDecodeError:
                    continue
    return total


def page_jobs(split: str) -> list[dict]:
    jobs = []
    for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8"):
        g = json.loads(line)
        benchmark, task, agent = g["key"].split("|")
        seen = set()
        for s in g["states"]:
            i = int(s["i"])
            if s["l0"] in seen:
                continue
            seen.add(s["l0"])
            jobs.append({"key": g["key"], "state": i, "l0": s["l0"],
                         "path": f"screenshots/{benchmark}/{agent}/{task}/screenshot_step_{i}.png"})
    return jobs


def task_image_jobs(split: str) -> list[dict]:
    jobs, seen = [], set()
    for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8"):
        g = json.loads(line)
        for url in re.findall(r"url: '([^']+)'", g["goal"]):
            if url not in seen:
                seen.add(url)
                jobs.append({"url": url})
    return jobs


def run(kind: str, split: str, usd_cap: float, dry: bool, workers: int = 4) -> None:
    pages = kind == "pages"
    out = OUT / (f"vision_{split}.jsonl" if pages else "vision_task_images.jsonl")
    jobs = page_jobs(split) if pages else task_image_jobs(split)
    ident = (lambda j: (j["key"], j["state"])) if pages else (lambda j: j["url"])
    done = set()
    if out.exists():
        for l in out.open(encoding="utf-8"):
            try:
                r = json.loads(l)
            except json.JSONDecodeError:
                continue  # a line cut by a stopped run; that image is described again
            done.add((r["key"], r["state"]) if pages else r["url"])
    todo = [j for j in jobs if ident(j) not in done]
    used = spent([OUT / "vision_dev.jsonl", OUT / "vision_test.jsonl", OUT / "vision_task_images.jsonl"])
    print(f"{kind} {split}: {len(jobs)} images, {len(todo)} to describe; vision spend so far ${used:.4f}; cap ${usd_cap}", flush=True)
    if dry or not todo:
        return
    load_env()
    if not os.environ.get("OPENAI_API_KEY"):
        sys.exit("OPENAI_API_KEY is not set. Put it in decision-model-verifier/.env (never in chat).")
    prompt, keys = (PAGE_PROMPT, FIELDS) if pages else (TASK_PROMPT, ["what", "details", "text"])
    state = {"used": used, "fails": 0, "n": 0, "stop": False}

    def work(j: dict) -> None:
        if state["stop"]:
            return
        try:
            url = RESOLVE + quote(j["path"]) if pages else j["url"]
            try:
                image = fetch(url)  # held in memory only; never written to disk
            except Exception:  # noqa: BLE001
                if pages or "-xl-2." not in url:
                    raise
                image = fetch(url.replace("-xl-2.", "-xl-1."))  # the benchmark's second image host (xl-2 returned 530)
            mime = "image/png" if url.lower().endswith(".png") else "image/jpeg"
            facts, usage = describe(image, mime, prompt, keys)
            row = {**j, "sha256": hashlib.sha256(image).hexdigest(), "bytes": len(image), "model": MODEL,
                   "facts": facts, "usage": usage}
        except Exception as error:  # noqa: BLE001 - one failed image should not stop the run
            with _lock:
                state["fails"] += 1
                print("fail", ident(j), repr(error)[:160], flush=True)
            return
        with _lock:
            state["used"] += cost(usage)
            state["n"] += 1
            with open_append(out) as f:
                f.write(json.dumps(row) + "\n")
            if state["used"] > usd_cap:
                state["stop"] = True
                print("stopping: vision spend passed the cap", flush=True)
            if state["n"] % 100 == 0:
                print(f"  {state['n']}/{len(todo)} described, vision spend ${state['used']:.4f}", flush=True)

    with ThreadPoolExecutor(workers) as pool:
        list(pool.map(work, todo))
    print(f"done: {state['n']} described, {state['fails']} failed; vision spend ${state['used']:.4f}")


def load(split: str) -> tuple[dict[str, dict[int, str]], dict[str, str]]:
    """{run key: {state index: one-line description}} for every state (via its L0 id), and {image url: description}."""
    by_l0: dict[tuple[str, str], str] = {}
    path = OUT / f"vision_{split}.jsonl"
    for l in path.open(encoding="utf-8"):
        try:
            r = json.loads(l)
        except json.JSONDecodeError:
            continue
        parts = [f"{name}: {r['facts'].get(k, 'none')}" for k, name in
                 zip(FIELDS, ["page", "images", "messages", "popup", "counters", "text in images"])
                 if r["facts"].get(k, "none").strip().lower() not in ("none", "", "n/a")]
        by_l0[(r["key"], r["l0"])] = "; ".join(parts)
    pages: dict[str, dict[int, str]] = {}
    for line in (OUT / f"graphs_{split}.jsonl").open(encoding="utf-8"):
        g = json.loads(line)
        pages[g["key"]] = {int(s["i"]): by_l0[(g["key"], s["l0"])] for s in g["states"] if (g["key"], s["l0"]) in by_l0}
    images: dict[str, str] = {}
    tpath = OUT / "vision_task_images.jsonl"
    if tpath.exists():
        for l in tpath.open(encoding="utf-8"):
            r = json.loads(l)
            f = r["facts"]
            images[r["url"]] = "; ".join(f"{k}: {f[k]}" for k in ("what", "details", "text") if f.get(k, "none").lower() != "none")
    return pages, images


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["pages", "task-images"])
    ap.add_argument("split", choices=["dev", "test"])
    ap.add_argument("--usd-cap", type=float, default=0.0)
    ap.add_argument("--dry", action="store_true")
    ap.add_argument("--workers", type=int, default=4)
    a = ap.parse_args()
    run(a.kind, a.split, a.usd_cap, a.dry, a.workers)
