"""Step 5: run the eval. One run = one config x the case set x R reps.

Harness rules this follows (each one prevents a classic "the eval lied to me" bug):
  * Calls the real pipeline (assistant.answer), not a re-implementation.
  * Infra failures (timeouts, 429s after retries, judge crashes) go to errors.jsonl and are
    NOT scored as wrong answers. Otherwise a bad network day looks like a worse model.
  * Truncated outputs (max_tokens) and refusals are flagged, not silently averaged in.
  * Asserts the model that served the request is the one you asked for.
  * Saves the full trace per case so any surprising number can be traced to a transcript.
  * Resumable: re-running the same --name skips (case, rep) pairs already done.
  * With caching on, sends ONE request first and waits for it, so the cache is written
    before the parallel requests arrive (N simultaneous cold requests all pay full price).
"""
from __future__ import annotations

import json
import random
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor, as_completed

import anthropic

from .assistant import answer
from .config import EVAL_DIR, RUNS_DIR, RAGConfig
from .judge import code_checks, judge


def load_cases(path=None, n=None, types=None, seed=0):
    cases = [json.loads(l) for l in open(path or EVAL_DIR / "cases.jsonl")]
    cases = [c for c in cases if c.get("verified") is not False]  # human-rejected cases are out
    if types:
        cases = [c for c in cases if c["type"] in types]
    if n and n < len(cases):
        # stratified by type so a small run still covers every type
        rng = random.Random(seed)
        by = {}
        for c in cases:
            by.setdefault(c["type"], []).append(c)
        for v in by.values():
            rng.shuffle(v)
        picked, i = [], 0
        while len(picked) < n:
            for t in sorted(by):
                if i < len(by[t]) and len(picked) < n:
                    picked.append(by[t][i])
            i += 1
        cases = picked
    return cases


def confirm_spend(n_calls: int, per_call: float, yes: bool, what: str):
    est = n_calls * per_call
    print(f"{what}: ~{n_calls} API calls, rough estimate ${est:.2f} (actual cost is printed from real usage).")
    if yes:
        return
    if not sys.stdin.isatty():
        sys.exit("refusing to spend without --yes in a non-interactive shell")
    if input("proceed? [y/N] ").strip().lower() != "y":
        sys.exit("cancelled")


def classify_error(e: Exception) -> str:
    if isinstance(e, anthropic.RateLimitError):
        return "rate_limited"
    if isinstance(e, anthropic.APITimeoutError):
        return "timeout"
    if isinstance(e, anthropic.APIConnectionError):
        return "connection"
    if isinstance(e, anthropic.APIStatusError):
        return f"api_{e.status_code}"
    return type(e).__name__


def run_one(case, rep, retriever, cfg, do_judge):
    t = answer(case["question"], retriever, cfg)
    t.pop("_messages_out", None)
    if t["served_model"] != cfg.model and not t["fallback_ran"]:
        raise RuntimeError(f"served model {t['served_model']} != requested {cfg.model}")
    row = {
        "case_id": case["id"], "rep": rep, "type": case["type"], "question": case["question"],
        "reference_answer": case["reference_answer"], "gold_asin": case["gold_asin"],
        "must_abstain": case["must_abstain"], "verified": case.get("verified"),
        "status": "truncated" if t["stop_reason"] == "max_tokens" else
                  "refusal" if t["stop_reason"] == "refusal" else "ok",
        "trace": t,
        "checks": code_checks(case, t),
    }
    if do_judge and row["status"] == "ok":
        if cfg.mock:
            # The mock never abstains, so it fails every unanswerable case - a "bluffing model" baseline.
            row["grade"] = {"rationale": "mock", "abstained": False, "grounded": True,
                            "correct": (not case["must_abstain"]) and row["checks"]["cited_gold_product"]}
            row["judge"] = {"judge_model": "mock", "judge_cost_usd": 0.0}
        else:
            row["grade"], row["judge"] = judge(case, t)
    return row


def run(cfg: RAGConfig, name: str | None = None, n: int | None = None, reps: int = 1,
        concurrency: int = 4, types=None, do_judge: bool = True, yes: bool = False, cases_path=None):
    from .retrieve import Retriever

    cases = load_cases(cases_path, n, types)
    name = name or time.strftime("%Y%m%d-%H%M%S") + f"-{cfg.model}-{cfg.retriever}-k{cfg.k}" + \
        ("-cache" if cfg.caching else "-nocache") + (f"-{cfg.effort}") + ("-mock" if cfg.mock else "")
    out_dir = RUNS_DIR / name
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    res_path, err_path = out_dir / "results.jsonl", out_dir / "errors.jsonl"
    done = set()
    if res_path.exists():
        done = {(r["case_id"], r["rep"]) for r in map(json.loads, open(res_path))}
    todo = [(c, r) for r in range(reps) for c in cases if (c["id"], r) not in done]
    if not todo:
        print(f"nothing to do; {out_dir} is complete")
        return out_dir
    if not cfg.mock:
        per = 0.03 if "opus" in cfg.model else 0.015
        confirm_spend(len(todo) * (2 if do_judge else 1), per / (2 if do_judge else 1), yes,
                      f"eval run '{name}' ({len(todo)} case-reps)")

    retriever = Retriever()
    lock = threading.Lock()
    total = len(todo)
    stats = {"ok": 0, "err": 0}

    def record(path, obj):
        with lock, open(path, "a") as f:
            f.write(json.dumps(obj) + "\n")

    def task(item):
        case, rep = item
        try:
            row = run_one(case, rep, retriever, cfg, do_judge)
            record(res_path, row)
            stats["ok"] += 1
        except Exception as e:  # noqa: BLE001 - every failure must be recorded, none scored
            record(err_path, {"case_id": case["id"], "rep": rep, "error_class": classify_error(e), "error": str(e)[:500]})
            stats["err"] += 1
        done_n = stats["ok"] + stats["err"]
        if done_n % 10 == 0 or done_n == total:
            print(f"  {done_n}/{total} done ({stats['err']} errors)", flush=True)

    t0 = time.time()
    if cfg.caching and concurrency > 1:
        task(todo[0])  # warm the cache before fanning out
        todo = todo[1:]
    with ThreadPoolExecutor(concurrency) as ex:
        list(as_completed([ex.submit(task, it) for it in todo]))
    print(f"finished in {time.time() - t0:.0f}s -> {out_dir}")
    from .report import summarize
    summarize(out_dir)
    return out_dir


def judge_selftest(n: int = 12, yes: bool = False):
    """Feed the judge answers whose grade we KNOW, and check it agrees.
       oracle: the reference answer itself, with the gold product's real chunks -> should be correct
       null:   "I don't know"                                                -> correct only if unanswerable
       swap:   another case's reference answer                                -> should be incorrect
    """
    from .retrieve import Retriever

    cases = load_cases(n=n)
    confirm_spend(len(cases) * 3, 0.01, yes, "judge self-test")
    r = Retriever()
    chunks_by_asin = {}
    for c in r.chunks:
        chunks_by_asin.setdefault(c["asin"], []).append(c)
    expect_fail = {"oracle": 0, "null": 0, "swap": 0}
    totals = {"oracle": 0, "null": 0, "swap": 0}
    for i, case in enumerate(cases):
        ctx = {c["chunk_id"]: c["text"] for c in chunks_by_asin[case["gold_asin"]][:8]}
        other = cases[(i + 1) % len(cases)]
        probes = {
            "oracle": case["reference_answer"],
            "null": "Sorry, I don't have that information.",
            "swap": other["reference_answer"] if other["type"] != "unanswerable" else "It's $19.99 and comes in black.",
        }
        for kind, ans in probes.items():
            g, _ = judge(case, {"context": ctx, "spoken": ans})
            want = (kind == "oracle") or (kind == "null" and case["must_abstain"])
            if kind == "swap" and case["must_abstain"]:
                want = False
            totals[kind] += 1
            if g["correct"] != want:
                expect_fail[kind] += 1
                print(f"  MISGRADE {kind:6} {case['id']}: judge said correct={g['correct']}, expected {want}  ({g['rationale'][:120]})")
    print("\njudge self-test (misgrades / probes):")
    for k in totals:
        print(f"  {k:6}: {expect_fail[k]}/{totals[k]}")
    print("Any misgrade here is a judge bug to fix BEFORE trusting eval numbers.")
