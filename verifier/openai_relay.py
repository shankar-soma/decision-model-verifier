"""A local relay between UV and the OpenAI API: logs the exact token usage of every response and stops at a dollar cap."""
from __future__ import annotations

import argparse
import json
import os
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.error import HTTPError
from urllib.request import Request, urlopen

from verifier.data import read_jsonl
from verifier.models import load_env

PRICES = {"gpt-5.2": (1.75, 14.00)}


def cost(model: str, usage: dict) -> float:
    price_in, price_out = PRICES[model]
    return (usage.get("prompt_tokens", 0) * price_in + usage.get("completion_tokens", 0) * price_out) / 1e6


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cap", type=float, required=True, help="stop sending once logged spend reaches this (USD)")
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    load_env()
    key = os.environ["OPENAI_API_KEY"]
    args.log.parent.mkdir(parents=True, exist_ok=True)
    spent = [sum(r["usd"] for r in read_jsonl(args.log)) if args.log.exists() else 0.0]
    lock = threading.Lock()

    class Relay(BaseHTTPRequestHandler):
        def reply(self, code: int, body: bytes) -> None:
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self):
            body = self.rfile.read(int(self.headers["Content-Length"]))
            model = json.loads(body).get("model")
            if model not in PRICES:
                return self.reply(400, json.dumps({"error": {"message": f"relay: no price for {model}"}}).encode())
            if spent[0] >= args.cap:
                return self.reply(400, json.dumps({"error": {"message": f"relay: cap ${args.cap} reached"}}).encode())
            request = Request("https://api.openai.com" + self.path, data=body, method="POST",
                              headers={"Authorization": f"Bearer {key}", "Content-Type": "application/json"})
            try:
                with urlopen(request, timeout=600) as response:
                    code, data = response.status, response.read()
            except HTTPError as error:
                code, data = error.code, error.read()
            if code == 200:
                usage = json.loads(data).get("usage") or {}
                row = {"time": time.time(), "model": model, "prompt_tokens": usage.get("prompt_tokens", 0),
                       "completion_tokens": usage.get("completion_tokens", 0),
                       "reasoning_tokens": (usage.get("completion_tokens_details") or {}).get("reasoning_tokens", 0),
                       "cached_tokens": (usage.get("prompt_tokens_details") or {}).get("cached_tokens", 0),
                       "usd": cost(model, usage)}
                with lock, args.log.open("a", encoding="utf-8") as stream:
                    spent[0] += row["usd"]
                    stream.write(json.dumps(row) + "\n")
            self.reply(code, data)

        def log_message(self, *_):
            pass

    print(f"relay on http://127.0.0.1:8780/v1 (as in the endpoint config), spent so far ${spent[0]:.3f} of ${args.cap}", flush=True)
    ThreadingHTTPServer(("127.0.0.1", 8780), Relay).serve_forever()


if __name__ == "__main__":
    main()
