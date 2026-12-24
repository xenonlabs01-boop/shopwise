"""Central knobs. Every experiment in this project is "change one knob, re-run the eval"."""
from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA_DIR = ROOT / "data"
INDEX_DIR = DATA_DIR / "index"
RUNS_DIR = Path(os.environ.get("SHOPWISE_RUNS_DIR", ROOT / "runs"))
EVAL_DIR = Path(os.environ.get("SHOPWISE_EVAL_DIR", ROOT / "evals"))

# The assistant model. Opus 5.5 is the default; try others with --model and let the
# eval tell you whether quality holds. (That decision is the PM's, not the code's.)
ANSWER_MODEL = os.environ.get("SHOPWISE_MODEL", "claude-opus-5-5")
# The judge should not be the model under test (self-preference bias), and it runs
# on every case, so a cheaper current-generation model is the usual choice.
JUDGE_MODEL = os.environ.get("SHOPWISE_JUDGE_MODEL", "claude-sonnet-5-5")
# Writes the eval cases. A strong model, because bad gold answers poison everything.
EVALGEN_MODEL = os.environ.get("SHOPWISE_EVALGEN_MODEL", "claude-opus-5-5")

# Embeddings: "openai" (API, text-embedding-3-small, ~$0.08 for this whole catalog) or
# "local" (BAAI/bge-small-en-v1.5 on your CPU, free but needs an idle machine).
# The index records which one built it; queries MUST use the same model or search is garbage.
EMBED_PROVIDER = os.environ.get("SHOPWISE_EMBED_PROVIDER", "openai")
OPENAI_EMBED_MODEL = "text-embedding-3-small"
EMBED_MODEL = "BAAI/bge-small-en-v1.5"  # local model

# $ per million tokens: (input, output, cache_read, cache_write_5m).
# Cache writes bill 1.25x input on the 5-minute TTL. Check current pricing before quoting
# these numbers to anyone: https://platform.claude.com/docs/en/about-claude/pricing
PRICES = {
    "claude-opus-5-5": (4.00, 20.00, 0.20, 5.00),
    "claude-opus-5": (5.00, 25.00, 0.50, 6.25),
    "claude-opus-4-8": (5.00, 25.00, 0.50, 6.25),
    "claude-sonnet-5-5": (2.00, 10.00, 0.10, 2.50),
    "claude-sonnet-5": (2.00, 10.00, 0.20, 2.50),
    "claude-haiku-5-5": (0.10, 0.50, 0.01, 0.125),  # prompts up to 100K tokens
}


def cost_usd(model: str, usage: dict) -> float | None:
    p = PRICES.get(model)
    if p is None or not usage:
        return None
    return (
        usage.get("input_tokens", 0) * p[0]
        + usage.get("output_tokens", 0) * p[1]
        + usage.get("cache_read_input_tokens", 0) * p[2]
        + usage.get("cache_creation_input_tokens", 0) * p[3]
    ) / 1e6


@dataclass
class RAGConfig:
    """One configuration of the system under test. Saved with every eval run."""

    model: str = ANSWER_MODEL
    retriever: str = "hybrid"  # bm25 | dense | hybrid
    k: int = 8  # chunks passed to the model
    max_chunks_per_product: int = 3  # diversity: stop one product hogging the context
    caching: bool = True  # cache_control on the stable system prompt
    effort: str = "low"  # low | medium | high | xhigh | max  (voice = latency-sensitive)
    max_tokens: int = 2048
    mock: bool = False  # fake LLM: exercise the pipeline without spending money
    notes: str = ""
    extra: dict = field(default_factory=dict)

    def to_dict(self):
        return asdict(self)
