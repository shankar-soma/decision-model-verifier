"""OpenAI embeddings (text-embedding-3-large), cached on disk by content hash; each text is embedded once."""
from __future__ import annotations

import json
import os
from pathlib import Path
import sys
import time
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen

import numpy as np

from verifier.data import read_jsonl, open_append
from verifier.graph.requirements import OPENAI_URL
from verifier.models import digest

EMBED_MODEL = "text-embedding-3-large"
DIMENSIONS = 1024  # the model's supported shortening; keeps the cache small
BATCH = 256


class Embedder:
    def __init__(self, path: Path, offline: bool = False):
        """offline: stop before any request if a text has no saved vector."""
        self.path, self.offline = path, offline
        self.cache = {r["id"]: np.array(r["v"], dtype=np.float32) for r in read_jsonl(path)}

    def _ident(self, text: str) -> str:
        return digest(EMBED_MODEL, str(DIMENSIONS), text)

    def _post(self, texts: list[str]) -> list[list[float]]:
        body = json.dumps({"model": EMBED_MODEL, "input": texts, "dimensions": DIMENSIONS}).encode()
        for attempt in range(5):
            try:
                req = Request(f"{OPENAI_URL}/embeddings", data=body, method="POST",
                              headers={"Authorization": "Bearer " + os.environ["OPENAI_API_KEY"], "Content-Type": "application/json"})
                with urlopen(req, timeout=120) as r:
                    data = json.load(r)["data"]
                return [d["embedding"] for d in sorted(data, key=lambda d: d["index"])]
            except (HTTPError, URLError, TimeoutError) as error:
                code = getattr(error, "code", None)
                if (code is None or code in (429, 500, 502, 503, 504)) and attempt < 4:
                    time.sleep(2 ** attempt * 3)
                    continue
                raise RuntimeError(f"OpenAI embeddings failed: HTTP {code}") from None
        raise RuntimeError("OpenAI retry limit reached")

    def vectors(self, texts: list[str]) -> dict[str, np.ndarray]:
        todo = sorted({t for t in texts if self._ident(t) not in self.cache})
        if todo and self.offline:
            sys.exit(f"{len(todo)} texts have no saved embedding in {self.path} and offline is set. Nothing was sent.")
        if todo:
            if not os.environ.get("OPENAI_API_KEY"):
                sys.exit("OPENAI_API_KEY is not set. Put it in decision-model-verifier/.env (never in chat).")
            print(f"  embedding {len(todo)} new texts with {EMBED_MODEL}")
            with open_append(self.path) as stream:
                for i in range(0, len(todo), BATCH):
                    part = [t if t.strip() else "(empty)" for t in todo[i:i + BATCH]]
                    for text, vector in zip(todo[i:i + BATCH], self._post(part)):
                        v = np.array(vector, dtype=np.float32)
                        self.cache[self._ident(text)] = v / (np.linalg.norm(v) or 1.0)
                        stream.write(json.dumps({"id": self._ident(text), "v": [round(float(x), 6) for x in v]}) + "\n")
        return {t: self.cache[self._ident(t)] / (np.linalg.norm(self.cache[self._ident(t)]) or 1.0) for t in texts}
