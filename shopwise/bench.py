"""Experiments that isolate one variable each.

retrieval_eval  FREE (no LLM). hit@k and MRR for bm25 vs dense vs hybrid across k.
                Run this first, every time you touch chunking or retrieval.
cache_bench     A/B: identical questions with prompt caching on vs off, interleaved so
                time-of-day drift hits both arms equally. Reports $/query and TTFT.
multiturn_demo  a 5-turn conversation, caching on vs off, per-turn token breakdown.
                This is where caching savings get big: turn N re-reads turns 1..N-1.
load_test       p50/p95/p99 under increasing concurrency. Tails grow under load
                (queueing, rate limits, retries) long before medians move.
"""
from __future__ import annotations

import random
import threading
import time
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace

from .assistant import answer
from .config import RAGConfig
from .metrics import latency_summary
from .run_eval import classify_error, confirm_spend, load_cases


def retrieval_eval(ks=(1, 3, 5, 8, 15), modes=("bm25", "dense", "hybrid"), max_per_product=3):
    from .retrieve import Retriever

    cases = load_cases()
    r = Retriever()
    if len(r.modes) < len(modes):
        print(f"embeddings not built yet - evaluating {r.modes} only\n")
    modes = [m for m in modes if m in r.modes]
    kmax = max(ks)
    print(f"retrieval eval on {len(cases)} cases (gold = the product the case was written about)\n")
    print(f"{'mode':8} {'type':13}" + "".join(f"  hit@{k:<3}" for k in ks) + "    MRR   p50 ms  p95 ms")
    for mode in modes:
        ranks, lat, by_type = [], [], defaultdict(list)
        for c in cases:
            hits, t = r.search(c["question"], mode=mode, k=kmax, max_per_product=max_per_product)
            # the context slot where the gold product first appears (what the model sees)
            slot = next((h.rank for h in hits if h.asin == c["gold_asin"]), None)
            ranks.append(slot)
            by_type[c["type"]].append(slot)
            lat.append(t["retrieval_ms"])
        s = latency_summary(lat)
        for t, rs in [("ALL", ranks)] + sorted(by_type.items()):
            row = "".join(f"  {sum(1 for x in rs if x and x <= k) / len(rs):6.1%}" for k in ks)
            mrr = sum(1 / x for x in rs if x) / len(rs)
            tail = f"  {s['p50']:6.1f}  {s['p95']:6.1f}" if t == "ALL" else ""
            print(f"{mode if t == 'ALL' else '':8} {t:13}{row}  {mrr:6.3f}{tail}")
        print()
    print("hit@k = gold product appears in the first k context slots given to the model.\n"
          "Discovery cases are a LOWER bound: other products may also satisfy the need.")


def _pick_questions(n, seed=0):
    cases = [c for c in load_cases() if c["type"] in ("spec", "review")]
    random.Random(seed).shuffle(cases)
    return [c["question"] for c in cases[:n]]


def cache_bench(cfg: RAGConfig, n: int = 20, yes: bool = False):
    from .retrieve import Retriever

    qs = _pick_questions(n)
    if not cfg.mock:
        confirm_spend(2 * len(qs), 0.02, yes, "cache A/B benchmark")
    r = Retriever()
    arms = {"cache_on": replace(cfg, caching=True), "cache_off": replace(cfg, caching=False)}
    rows = defaultdict(list)
    rng = random.Random(1)
    for i, q in enumerate(qs):
        order = list(arms)
        rng.shuffle(order)  # interleave + randomise order within each pair
        for arm in order:
            t = answer(q, r, arms[arm])
            rows[arm].append(t)
        print(f"  {i + 1}/{len(qs)}", end="\r", flush=True)
    print()
    print(f"{'arm':10} {'$/query':>9} {'$/1k':>8} {'cache_read':>11} {'cache_write':>12} {'uncached':>9}"
          f" {'ttft p50':>9} {'ttft p95':>9} {'1st word p50':>13}")
    for arm, ts in rows.items():
        n_ = len(ts)
        cost = sum(t["cost_usd"] or 0 for t in ts) / n_
        u = defaultdict(int)
        for t in ts:
            for k, v in t["usage"].items():
                u[k] += v
        ttft = latency_summary([t["timing"]["ttft_ms"] for t in ts])
        fw = latency_summary([t["timing"]["time_to_first_word_ms"] for t in ts])
        print(f"{arm:10} {cost:9.5f} {cost * 1000:8.2f} {u['cache_read_input_tokens'] / n_:11.0f} "
              f"{u['cache_creation_input_tokens'] / n_:12.0f} {u['input_tokens'] / n_:9.0f} "
              f"{ttft['p50']:9.0f} {ttft['p95']:9.0f} {fw['p50']:13.0f}")
    print("\nRead it like a PM: what fraction of the prompt is the cacheable prefix? Caching only discounts\n"
          "that part. Here the retrieved documents change every query, so they can't be cached in single-turn\n"
          "mode - see multiturn-demo for where the savings compound. If cache_read is 0 in the cache_on arm,\n"
          "something is invalidating the prefix (or it's below the model's minimum cacheable length).")


DEMO_TURNS = [
    "I need a new water filter for my GE refrigerator",
    "how often do people say they replace it?",
    "is it hard to install?",
    "does it reduce lead?",
    "what does it cost?",
]


def multiturn_demo(cfg: RAGConfig, yes: bool = False):
    from .retrieve import Retriever

    if not cfg.mock:
        confirm_spend(2 * len(DEMO_TURNS), 0.03, yes, "multi-turn caching demo")
    r = Retriever()
    for arm in (True, False):
        c = replace(cfg, caching=arm)
        hist, total = [], 0.0
        print(f"\n--- caching {'ON' if arm else 'OFF'} ---")
        print(f"{'turn':>4} {'uncached':>9} {'cache_read':>11} {'cache_write':>12} {'output':>7} {'$':>9} {'ttft':>6}")
        for i, q in enumerate(DEMO_TURNS, 1):
            t = answer(q, r, c, hist)
            hist = t["_messages_out"]
            u = t["usage"]
            total += t["cost_usd"] or 0
            print(f"{i:4} {u['input_tokens']:9} {u['cache_read_input_tokens']:11} {u['cache_creation_input_tokens']:12} "
                  f"{u['output_tokens']:7} {t['cost_usd'] or 0:9.5f} {t['timing']['ttft_ms'] or 0:6.0f}")
        print(f"conversation total ${total:.4f}")


def load_test(cfg: RAGConfig, levels=(1, 4, 8), per_level: int = 24, yes: bool = False):
    from .retrieve import Retriever

    qs = _pick_questions(per_level, seed=5)
    if not cfg.mock:
        confirm_spend(len(levels) * len(qs), 0.02, yes, "load test")
    r = Retriever()
    print(f"{'conc':>4} {'n':>4} {'err':>4} {'QPS':>6} | time-to-first-word ms: {'p50':>6} {'p95':>6} {'p99':>6} {'max':>6}")
    for conc in levels:
        lat, errs, lock = [], defaultdict(int), threading.Lock()

        def one(q):
            try:
                t = answer(q, r, cfg)
                with lock:
                    lat.append(t["timing"]["time_to_first_word_ms"])
            except Exception as e:  # noqa: BLE001
                with lock:
                    errs[classify_error(e)] += 1

        answer(qs[0], r, cfg)  # warm the cache so every level starts equal
        t0 = time.time()
        with ThreadPoolExecutor(conc) as ex:
            list(ex.map(one, qs))
        wall = time.time() - t0
        s = latency_summary(lat)
        print(f"{conc:4} {len(qs):4} {sum(errs.values()):4} {len(lat) / wall:6.2f} | "
              f"{'':22}{s['p50'] or 0:6.0f} {s['p95'] or 0:6.0f} {s['p99'] or 0:6.0f} {s['max'] or 0:6.0f}"
              f"{'  errors: ' + str(dict(errs)) if errs else ''}")
    print(f"\nWith n={len(qs)} per level, p99 is effectively the max - treat it as a hint. "
          f"A trustworthy p99 needs ~1000 requests.")
