"""The product itself: question -> retrieve -> generate -> spoken answer + trace.

The eval runner calls exactly this function. Never let an eval re-implement the
pipeline - then you're measuring a different system than the one you ship.
"""
from __future__ import annotations

import re
import time

from .config import RAGConfig, cost_usd
from .llm import generate
from .prompts import SYSTEM_PROMPT, user_turn

SPOKEN_RE = re.compile(r"<spoken>(.*?)</spoken>", re.S)
SOURCES_RE = re.compile(r"<sources>(.*?)</sources>", re.S)


def parse(text: str) -> tuple[str, list[str], bool]:
    m = SPOKEN_RE.search(text)
    spoken = m.group(1).strip() if m else text.strip()
    s = SOURCES_RE.search(text)
    raw = s.group(1).strip() if s else ""
    sources = [] if raw.upper() in ("", "NONE") else [x.strip() for x in raw.split(",") if x.strip()]
    return spoken, sources, bool(m)


def answer(question: str, retriever, cfg: RAGConfig, history: list | None = None) -> dict:
    t0 = time.perf_counter()
    hits, rt = retriever.search(question, mode=cfg.retriever, k=cfg.k,
                                max_per_product=cfg.max_chunks_per_product)
    messages = list(history or []) + [{"role": "user", "content": user_turn(question, hits)}]
    out = generate(cfg, SYSTEM_PROMPT, messages)
    spoken, sources, well_formed = parse(out["text"])
    return {
        "question": question,
        "retrieved": [{"chunk_id": h.chunk_id, "asin": h.asin, "kind": h.kind, "rank": h.rank} for h in hits],
        "context": {h.chunk_id: h.text for h in hits},
        "spoken": spoken,
        "sources": sources,
        "well_formed": well_formed,
        "raw_text": out["text"],
        "stop_reason": out["stop_reason"],
        "requested_model": out["requested_model"],
        "served_model": out["served_model"],
        "fallback_ran": out["fallback_ran"],
        "request_id": out["request_id"],
        "usage": out["usage"],
        "cost_usd": cost_usd(out["served_model"], out["usage"]),
        "timing": {
            **{k: round(v, 1) for k, v in rt.items()},
            "ttft_ms": out["ttft_ms"] and round(out["ttft_ms"], 1),
            "first_text_ms": out["first_text_ms"] and round(out["first_text_ms"], 1),
            "llm_total_ms": round(out["total_ms"], 1),
            # What the customer experiences before the speaker starts talking
            # (ignoring speech-to-text and text-to-speech, which a real device adds).
            "time_to_first_word_ms": round(rt["retrieval_ms"] + (out["first_text_ms"] or out["total_ms"]), 1),
            # mock mode: the LLM's time is simulated, so add it instead of using the wall clock
            "e2e_ms": round(rt["retrieval_ms"] + out["total_ms"] if cfg.mock else (time.perf_counter() - t0) * 1000, 1),
        },
        "_messages_out": messages + [{"role": "assistant", "content": out["text"]}],
    }


def chat(cfg: RAGConfig):
    """Interactive multi-turn session. Watch cache_read grow turn over turn."""
    from .retrieve import Retriever

    r = Retriever()
    print(f"index loaded in {r.load_s:.1f}s | model={cfg.model} retriever={cfg.retriever} "
          f"caching={cfg.caching} effort={cfg.effort} mock={cfg.mock}\n(ctrl-c to quit)\n")
    history: list = []
    while True:
        try:
            q = input("you> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            continue
        t = answer(q, r, cfg, history)
        history = t["_messages_out"]
        u, tm = t["usage"], t["timing"]
        print(f"shopwise> {t['spoken']}")
        print(f"   [first word {tm['time_to_first_word_ms']:.0f}ms | ttft {tm['ttft_ms']}ms | total {tm['e2e_ms']:.0f}ms | "
              f"in {u['input_tokens']} cache_read {u['cache_read_input_tokens']} cache_write {u['cache_creation_input_tokens']} "
              f"out {u['output_tokens']} | ${t['cost_usd'] or 0:.4f} | sources {t['sources']}]\n")
