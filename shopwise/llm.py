"""The one place that calls Claude. It streams, and it times three different things:

  ttft_ms        time to the first streamed content of ANY kind. With thinking on
                 (always, on Opus 5.5) the first content is usually a thinking block.
  first_text_ms  time to the first word the customer would actually HEAR. This is the
                 number a voice product lives or dies on. It is TTFT + thinking time.
  total_ms       time to the last token.

Most dashboards say "TTFT" and mean one of the first two without saying which. Ask.

It also records usage straight from the API (input / output / cache read / cache write),
because estimated token counts are wrong often enough to flip a cost comparison.
"""
from __future__ import annotations

import random
import re
import time

import anthropic

from .config import RAGConfig

# Models that accept the server-side refusal fallback. On a safety decline the API
# re-runs the request on a fallback model inside the same call instead of failing.
FALLBACK_MODELS = {"claude-opus-5-5", "claude-opus-5", "claude-sonnet-5-5",
                   "claude-fable-5-2", "claude-fable-5-1"}

_client = None


def client() -> anthropic.Anthropic:
    global _client
    if _client is None:
        _client = anthropic.Anthropic(max_retries=4)
    return _client


def parse(**req):
    """Structured-output call (judge, eval generator), with the refusal fallback where supported."""
    if req["model"] in FALLBACK_MODELS:
        req = {**req, "betas": ["server-side-fallback-2026-07-01"], "fallbacks": "default"}
    resp = client().beta.messages.parse(**req)
    if resp.stop_reason == "refusal" or resp.parsed_output is None:
        raise RuntimeError(f"no parsed output (stop_reason={resp.stop_reason})")
    return resp


def build_request(cfg: RAGConfig, system: str, messages: list) -> dict:
    sys_block = {"type": "text", "text": system}
    if cfg.caching:
        # Explicit breakpoint at the end of the stable prefix (system prompt). Retrieved
        # docs + question come after it, so every request can READ this entry.
        sys_block["cache_control"] = {"type": "ephemeral"}
    req = dict(
        model=cfg.model,
        max_tokens=cfg.max_tokens,
        system=[sys_block],
        messages=messages,
        output_config={"effort": cfg.effort},
    )
    if cfg.caching and len(messages) > 1:
        # Multi-turn: automatic caching moves a breakpoint to the end of the conversation,
        # so turn N re-reads turns 1..N-1 from cache instead of paying for them again.
        req["cache_control"] = {"type": "ephemeral"}
    if cfg.model in FALLBACK_MODELS:
        req["betas"] = ["server-side-fallback-2026-07-01"]
        req["fallbacks"] = "default"
    return req


def generate(cfg: RAGConfig, system: str, messages: list) -> dict:
    if cfg.mock:
        return _mock_generate(cfg, system, messages)
    req = build_request(cfg, system, messages)
    t0 = time.perf_counter()
    ttft = first_text = None
    text_parts = []
    with client().beta.messages.stream(**req) as stream:
        for event in stream:
            now = (time.perf_counter() - t0) * 1000
            if event.type in ("content_block_start", "content_block_delta") and ttft is None:
                ttft = now
            if event.type == "content_block_delta" and event.delta.type == "text_delta":
                if first_text is None:
                    first_text = now
                text_parts.append(event.delta.text)
        msg = stream.get_final_message()
    total = (time.perf_counter() - t0) * 1000

    u = msg.usage
    usage = {
        "input_tokens": u.input_tokens or 0,
        "output_tokens": u.output_tokens or 0,
        "cache_read_input_tokens": getattr(u, "cache_read_input_tokens", 0) or 0,
        "cache_creation_input_tokens": getattr(u, "cache_creation_input_tokens", 0) or 0,
    }
    fallback_ran = any(getattr(it, "type", None) == "fallback_message" for it in (getattr(u, "iterations", None) or []))
    text = "".join(b.text for b in msg.content if b.type == "text")
    return {
        "text": text,
        "stop_reason": msg.stop_reason,
        "requested_model": cfg.model,
        "served_model": msg.model,
        "fallback_ran": fallback_ran,
        "request_id": getattr(msg, "_request_id", None),
        "usage": usage,
        "ttft_ms": ttft,
        "first_text_ms": first_text,
        "total_ms": total,
    }


# --------------------------------------------------------------------------- mock
def _mock_generate(cfg: RAGConfig, system: str, messages: list) -> dict:
    """A fake model with a realistic latency *shape* (long right tail), so you can see
    why p95 >> p50 before spending a cent. Answers by quoting the first document."""
    last = messages[-1]["content"]
    last = last if isinstance(last, str) else last[-1]["text"]
    ids = re.findall(r'chunk_id="(c\d+)"', last)
    first_doc = re.search(r"<doc [^>]*>\n(.*?)\n</doc>", last, re.S)
    snippet = first_doc.group(1).split("\n")[-1][:160] if first_doc else ""
    in_tok = (len(system) + len(last)) // 4
    sys_tok = len(system) // 4
    cached = cfg.caching and getattr(_mock_generate, "warm", False)
    if cfg.caching:
        _mock_generate.warm = True
    ttft = random.lognormvariate(6.2 if cached else 6.5, 0.35)       # ~490ms vs ~665ms median
    think = random.lognormvariate(6.6, 0.6)                           # thinking: wide spread
    out_tok = random.randint(40, 110)
    total = ttft + think + out_tok / random.uniform(45, 80) * 1000
    time.sleep(min(total, 3000) / 1000 * 0.05)  # 5% of "real" time so mock runs stay quick
    return {
        "text": f"<spoken>[mock] Based on the listing: {snippet}</spoken>\n<sources>{ids[0] if ids else 'NONE'}</sources>",
        "stop_reason": "end_turn",
        "requested_model": cfg.model,
        "served_model": cfg.model,
        "fallback_ran": False,
        "request_id": None,
        "usage": {
            "input_tokens": in_tok - sys_tok if cached else (in_tok - sys_tok if cfg.caching else in_tok),
            "output_tokens": out_tok,
            "cache_read_input_tokens": sys_tok if cached else 0,
            "cache_creation_input_tokens": sys_tok if (cfg.caching and not cached) else 0,
        },
        "ttft_ms": ttft,
        "first_text_ms": ttft + think,
        "total_ms": total,
    }
