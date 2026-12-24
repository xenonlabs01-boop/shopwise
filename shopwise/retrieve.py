"""Step 3: retrieval. Three strategies so you can measure the difference yourself.

  bm25   - keyword match. Great at model numbers ("WR60X10141"), bad at paraphrase.
  dense  - embedding similarity. Great at "is it quiet?" ~ "noise level", bad at exact SKUs.
  hybrid - both, fused with Reciprocal Rank Fusion (RRF). Usually the safe default.

Shopping queries are full of part numbers AND fuzzy intent, which is why hybrid tends to win
here. Don't take that on faith: `python -m shopwise retrieval-eval` measures it.
"""
from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass

import numpy as np

from .config import INDEX_DIR
from .embed import make

TOKEN_RE = re.compile(r"[a-z0-9]+")
STOP = set("a an the and or of to for in on with is are it this that my i me do does can will be "
           "what which how any have has you your at by from as if so".split())


def tokenize(text: str) -> list[str]:
    return [t for t in TOKEN_RE.findall(text.lower()) if t not in STOP]


@dataclass
class Hit:
    chunk_id: str
    asin: str
    kind: str
    text: str
    score: float
    rank: int


class Retriever:
    def __init__(self):
        from rank_bm25 import BM25Okapi

        t0 = time.time()
        self.chunks = [json.loads(l) for l in open(INDEX_DIR / "chunks.jsonl")]
        self.bm25 = BM25Okapi([tokenize(c["text"]) for c in self.chunks])
        self.vecs, self.embedder = None, None
        meta = INDEX_DIR / "meta.json"
        if (INDEX_DIR / "embeddings.npy").exists() and meta.exists():
            m = json.loads(meta.read_text())
            if m["chunks"] == len(self.chunks):
                self.vecs = np.load(INDEX_DIR / "embeddings.npy")
                # Queries must be embedded by the SAME model that embedded the documents.
                self.embedder = make(m["embedder"])
        self.load_s = time.time() - t0

    @property
    def modes(self):
        return ("bm25", "dense", "hybrid") if self.vecs is not None else ("bm25",)

    # -- individual rankers return chunk indices, best first --
    def _bm25(self, query: str, n: int) -> list[int]:
        scores = self.bm25.get_scores(tokenize(query))
        return list(np.argsort(-scores)[:n])

    def _dense(self, query: str, n: int) -> list[int]:
        q = self.embedder.embed_query(query)
        scores = self.vecs @ q
        return list(np.argsort(-scores)[:n])

    def search(self, query: str, mode: str = "hybrid", k: int = 8,
               max_per_product: int = 3, pool: int = 50) -> tuple[list[Hit], dict]:
        if mode not in self.modes:
            raise RuntimeError(f"--retriever {mode} needs embeddings (none matching the current chunks). "
                               f"Run `python -m shopwise index`, or use --retriever bm25.")
        t0 = time.perf_counter()
        timings = {}
        if mode == "bm25":
            ranked = self._bm25(query, pool)
            scores = {i: 1 / (r + 1) for r, i in enumerate(ranked)}
            timings["bm25_ms"] = (time.perf_counter() - t0) * 1000
        elif mode == "dense":
            ranked = self._dense(query, pool)
            scores = {i: 1 / (r + 1) for r, i in enumerate(ranked)}
            timings["dense_ms"] = (time.perf_counter() - t0) * 1000
        elif mode == "hybrid":
            b = self._bm25(query, pool)
            t1 = time.perf_counter()
            d = self._dense(query, pool)
            timings["bm25_ms"] = (t1 - t0) * 1000
            timings["dense_ms"] = (time.perf_counter() - t1) * 1000
            # Reciprocal Rank Fusion: score = sum 1/(60 + rank). Rank-based, so the two
            # rankers' incomparable raw scores never need normalising.
            scores: dict[int, float] = {}
            for lst in (b, d):
                for r, i in enumerate(lst):
                    scores[i] = scores.get(i, 0.0) + 1.0 / (60 + r + 1)
        else:
            raise ValueError(f"unknown retriever {mode!r}")

        hits, per_product = [], {}
        for i in sorted(scores, key=lambda i: -scores[i]):
            c = self.chunks[i]
            if per_product.get(c["asin"], 0) >= max_per_product:
                continue
            per_product[c["asin"]] = per_product.get(c["asin"], 0) + 1
            hits.append(Hit(c["chunk_id"], c["asin"], c["kind"], c["text"], float(scores[i]), len(hits) + 1))
            if len(hits) >= k:
                break
        timings["retrieval_ms"] = (time.perf_counter() - t0) * 1000
        return hits, timings
