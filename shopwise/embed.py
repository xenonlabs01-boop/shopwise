"""Embedding providers. Both return L2-normalised float32 vectors.

PM note: the provider choice shows up in three places in your numbers:
  * index build time + one-off cost (API: minutes and cents; local: depends on your laptop)
  * per-query retrieval latency (API adds a network round trip, ~100-400 ms, to every
    question - watch retrieval_ms p95 in the report)
  * a vendor dependency in the request path (if the embedding API is down, search is down)
"""
from __future__ import annotations

import numpy as np

from .config import EMBED_MODEL, OPENAI_EMBED_MODEL


def _norm(v):
    v = np.asarray(v, dtype=np.float32)
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


class OpenAIEmbedder:
    name = f"openai:{OPENAI_EMBED_MODEL}"

    def __init__(self):
        import openai

        self.client = openai.OpenAI(max_retries=5)
        self.tokens_used = 0

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        out = []
        for i in range(0, len(texts), 256):  # well under the per-request token cap
            r = self.client.embeddings.create(model=OPENAI_EMBED_MODEL, input=texts[i:i + 256])
            self.tokens_used += r.usage.total_tokens
            out.extend(d.embedding for d in sorted(r.data, key=lambda d: d.index))
        return _norm(out)

    def embed_query(self, text: str) -> np.ndarray:
        r = self.client.embeddings.create(model=OPENAI_EMBED_MODEL, input=[text])
        return _norm(r.data[0].embedding)


class LocalEmbedder:
    name = f"local:{EMBED_MODEL}"

    def __init__(self):
        from fastembed import TextEmbedding

        self.model = TextEmbedding(EMBED_MODEL)
        self.tokens_used = 0

    def embed_documents(self, texts: list[str]) -> np.ndarray:
        return _norm(list(self.model.embed(texts, batch_size=32)))

    def embed_query(self, text: str) -> np.ndarray:
        return _norm(next(iter(self.model.query_embed([text]))))


def make(name_or_provider: str):
    if name_or_provider.startswith("openai"):
        return OpenAIEmbedder()
    if name_or_provider.startswith("local"):
        return LocalEmbedder()
    raise ValueError(f"unknown embedder {name_or_provider!r}")
