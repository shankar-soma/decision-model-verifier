from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import time
from urllib.error import HTTPError
from urllib.request import Request, urlopen

JEV_MODEL = "jev-1.14.0"
JEV_USD_PER_M = 0.042  # input tokens; output free. Check before reporting.
LLM_MODEL = "Qwen/Qwen3.8-27B"
# Output limit for the LLM (600 cut off some verdicts)
LLM_MAX_TOKENS = 2000


def post_json(url: str, body: dict, token: str, timeout: int = 180) -> dict:
    request = Request(url, data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                      headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
                      method="POST")
    for attempt in range(4):
        try:
            with urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except HTTPError as error:
            if error.code in {429, 500, 502, 503, 529} and attempt < 3:
                time.sleep(min(20, 2 ** attempt))
                continue
            raise RuntimeError(f"API HTTP {error.code} at {url}; response body omitted") from None
    raise RuntimeError("API retry limit reached")


def digest(*parts: str) -> str:
    return hashlib.sha256("|".join(parts).encode()).hexdigest()[:16]


def jev_request(text: str, questions: dict[str, str]) -> dict:
    body = {"model": JEV_MODEL, "state": {"record": text},
            "questions": {name: {"type": "noul", "instructions": q} for name, q in questions.items()}}
    start = time.perf_counter()
    out = post_json("https://api.typesafe.ai/v1/systemone", body, os.environ["JEV_API"])
    seconds = time.perf_counter() - start
    values = {name: float(out["answers"][name]["noul"]) for name in questions}
    return {"values": values, "usage": out.get("usage") or {}, "seconds": seconds}


def verdict_probability(tokens: list[dict]) -> float | None:
    """P(yes) / (P(yes) + P(no)) at the token right after the last 'Verdict'."""
    written = ""
    starts = []
    for t in tokens:
        starts.append(len(written))
        written += t["token"]
    marker = written.lower().rfind("verdict")
    if marker < 0:
        return None
    for start, t in zip(starts, tokens):
        word = t["token"].strip().strip("*'\".:").lower()
        if start > marker and word in ("yes", "no"):
            mass = {"yes": 0.0, "no": 0.0}
            for option in t.get("top_logprobs") or [t]:
                name = option["token"].strip().strip("*'\".:").lower()
                if name in mass:
                    mass[name] += math.exp(option["logprob"])
            total = mass["yes"] + mass["no"]
            return mass["yes"] / total if total else float(word == "yes")
    return None


def llm_request(text: str, system: str, model: str, url: str) -> dict:
    body = {"model": model, "temperature": 0, "max_tokens": LLM_MAX_TOKENS, "logprobs": True, "top_logprobs": 10,
            "chat_template_kwargs": {"enable_thinking": False},
            "messages": [{"role": "system", "content": system}, {"role": "user", "content": text}]}
    start = time.perf_counter()
    out = post_json(url.rstrip("/") + "/chat/completions", body, "local", timeout=900)
    seconds = time.perf_counter() - start
    choice = out["choices"][0]
    p = verdict_probability((choice.get("logprobs") or {}).get("content") or [])
    # An answer with no readable verdict counts as "no" (not successful, as in the official scorer).
    return {"values": {"p": 0.0 if p is None else p}, "parsed": p is not None,
            "usage": out.get("usage") or {}, "seconds": seconds, "text": choice["message"].get("content")}


def mock_request(text: str, names: list[str]) -> dict:
    """Stand-in for tests: depends on the input only, never on labels."""
    values = {n: int(digest(n, text)[:6], 16) / 16**6 for n in names}
    return {"values": values, "parsed": True, "usage": {"input_tokens": len(text) // 4, "output_tokens": 20,
            "prompt_tokens": len(text) // 4, "completion_tokens": 100}, "seconds": 0.01, "text": "mock"}


def load_env(path: Path | None = None) -> None:
    """Read KEY=VALUE lines from the repo's .env into the environment (existing variables win). Values are never printed."""
    path = path or Path(__file__).resolve().parents[1] / ".env"
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            name, value = line.split("=", 1)
            os.environ.setdefault(name.strip(), value.strip().strip('"').strip("'"))
