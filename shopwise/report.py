"""Step 6: turn raw rows into decisions.

summarize()  one run -> quality (with confidence intervals), abstention, grounding,
             latency percentiles (flagged when n is too small to trust), cost, cache share,
             errors, and a PASS/FAIL against launch criteria you set in evals/launch_criteria.json.
compare()    two runs on the same cases -> paired difference with a CI. This is how you
             answer "did my change help?" honestly.
calibrate()  export a blind sample for a human to grade, then score judge-vs-human agreement.
"""
from __future__ import annotations

import csv
import json
import random
from collections import defaultdict

from .config import EVAL_DIR, RUNS_DIR
from .metrics import cohen_kappa, latency_summary, paired_bootstrap, wilson

DEFAULT_CRITERIA = {
    "_comment": "Launch bar for the voice assistant. These are PRODUCT decisions - edit them.",
    "answer_correct_rate_min": 0.85,
    "false_answer_rate_on_unanswerable_max": 0.10,
    "grounded_rate_min": 0.95,
    "voice_ok_rate_min": 0.90,
    "p95_time_to_first_word_ms_max": 3000,
    "cost_per_1k_queries_usd_max": 30.0,
    "infra_error_rate_max": 0.02,
}


def load(run):
    d = RUNS_DIR / run if not str(run).startswith("/") else run
    rows = [json.loads(l) for l in open(d / "results.jsonl")] if (d / "results.jsonl").exists() else []
    errs = [json.loads(l) for l in open(d / "errors.jsonl")] if (d / "errors.jsonl").exists() else []
    cfg = json.loads((d / "config.json").read_text())
    return d, cfg, rows, errs


def criteria():
    p = EVAL_DIR / "launch_criteria.json"
    if not p.exists():
        EVAL_DIR.mkdir(exist_ok=True)
        p.write_text(json.dumps(DEFAULT_CRITERIA, indent=2))
    return json.loads(p.read_text())


def fmt_rate(k, n):
    p, lo, hi = wilson(k, n)
    return "n/a" if p is None else f"{p:6.1%}  [{lo:.0%}-{hi:.0%}]  ({k}/{n})"


def fmt_ms(x):
    return "   -  " if x is None else f"{x:6.0f}"


def summarize(run, quiet=False) -> dict:
    d, cfg, rows, errs = load(run)
    graded = [r for r in rows if "grade" in r]
    lines = [f"# Run: {d.name}",
             f"config: model={cfg['model']} retriever={cfg['retriever']} k={cfg['k']} caching={cfg['caching']} "
             f"effort={cfg['effort']} mock={cfg['mock']}",
             f"rows: {len(rows)} scored, {len(errs)} infra errors, "
             f"{sum(r['status'] == 'truncated' for r in rows)} truncated, {sum(r['status'] == 'refusal' for r in rows)} refusals", ""]

    # ---- quality ---------------------------------------------------------
    lines.append("## Quality (95% Wilson CI)")
    answerable = [r for r in graded if not r["must_abstain"]]
    unans = [r for r in graded if r["must_abstain"]]
    m = {}
    m["correct"] = (sum(r["grade"]["correct"] for r in graded), len(graded))
    m["answerable_correct"] = (sum(r["grade"]["correct"] for r in answerable), len(answerable))
    m["false_answer_on_unanswerable"] = (sum(not r["grade"]["abstained"] for r in unans), len(unans))
    m["over_abstain_on_answerable"] = (sum(r["grade"]["abstained"] for r in answerable), len(answerable))
    m["grounded"] = (sum(r["grade"]["grounded"] for r in graded), len(graded))
    m["voice_ok"] = (sum(r["checks"]["voice_ok"] for r in rows), len(rows))
    m["gold_product_retrieved"] = (sum(r["checks"]["gold_retrieved"] for r in answerable), len(answerable))
    for k, (a, b) in m.items():
        lines.append(f"  {k:32} {fmt_rate(a, b)}")
    lines.append("")
    lines.append("  by case type:            correct                 gold retrieved")
    by = defaultdict(list)
    for r in graded:
        by[r["type"]].append(r)
    for t, rs in sorted(by.items()):
        lines.append(f"    {t:14} {fmt_rate(sum(r['grade']['correct'] for r in rs), len(rs)):26} "
                     f"{fmt_rate(sum(r['checks']['gold_retrieved'] for r in rs), len(rs))}")
    # The most useful diagnostic in RAG: was a wrong answer a retrieval miss or a generation miss?
    wrong = [r for r in answerable if not r["grade"]["correct"]]
    if wrong:
        miss = sum(not r["checks"]["gold_retrieved"] for r in wrong)
        lines.append(f"\n  wrong answers on answerable cases: {len(wrong)} -> {miss} retrieval misses "
                     f"(gold product never reached the model), {len(wrong) - miss} generation misses")

    # ---- latency ---------------------------------------------------------
    lines.append("\n## Latency (ms)                n     p50    p90    p95    p99    max")
    lat = {}
    for key in ("retrieval_ms", "ttft_ms", "first_text_ms", "time_to_first_word_ms", "e2e_ms"):
        s = latency_summary([r["trace"]["timing"].get(key) for r in rows])
        lat[key] = s
        flag = "" if s["p95_reliable"] else "   <- p95/p99 unreliable at this n"
        if s["n"] and not s["p99_reliable"] and s["p95_reliable"]:
            flag = "   <- p99 unreliable at this n"
        lines.append(f"  {key:24} {s['n']:5} {fmt_ms(s['p50'])} {fmt_ms(s['p90'])} {fmt_ms(s['p95'])} "
                     f"{fmt_ms(s['p99'])} {fmt_ms(s['max'])}{flag}")
    if cfg["mock"]:
        lines.append("  (mock run: latencies are simulated)")

    # ---- cost & caching --------------------------------------------------
    n = len(rows) or 1
    answer_cost = sum(r["trace"]["cost_usd"] or 0 for r in rows)
    judge_cost = sum((r.get("judge") or {}).get("judge_cost_usd") or 0 for r in rows)
    tot = defaultdict(int)
    for r in rows:
        for k, v in r["trace"]["usage"].items():
            tot[k] += v
    prompt_total = tot["input_tokens"] + tot["cache_read_input_tokens"] + tot["cache_creation_input_tokens"]
    lines.append("\n## Cost & caching (from API usage)")
    lines.append(f"  assistant cost / query     ${answer_cost / n:.5f}   -> ${answer_cost / n * 1000:.2f} per 1k queries")
    lines.append(f"  judge cost (eval only)     ${judge_cost:.4f} total")
    if prompt_total:
        lines.append(f"  prompt tokens / query      {prompt_total / n:,.0f}  "
                     f"(cache read {tot['cache_read_input_tokens'] / prompt_total:.0%}, "
                     f"cache write {tot['cache_creation_input_tokens'] / prompt_total:.0%}, "
                     f"uncached {tot['input_tokens'] / prompt_total:.0%})")
        lines.append(f"  output tokens / query      {tot['output_tokens'] / n:,.0f}  (includes thinking)")
    if errs:
        lines.append(f"\n## Infra errors (NOT counted as wrong answers): "
                     f"{dict(_count(e['error_class'] for e in errs))}")

    # ---- launch criteria -------------------------------------------------
    c = criteria()
    rate = lambda k: (m[k][0] / m[k][1]) if m[k][1] else None  # noqa: E731
    checks = [
        ("answer_correct_rate", rate("answerable_correct"), c["answer_correct_rate_min"], ">="),
        ("false_answer_rate_on_unanswerable", rate("false_answer_on_unanswerable"), c["false_answer_rate_on_unanswerable_max"], "<="),
        ("grounded_rate", rate("grounded"), c["grounded_rate_min"], ">="),
        ("voice_ok_rate", rate("voice_ok"), c["voice_ok_rate_min"], ">="),
        ("p95_time_to_first_word_ms", lat["time_to_first_word_ms"]["p95"], c["p95_time_to_first_word_ms_max"], "<="),
        ("cost_per_1k_queries_usd", answer_cost / n * 1000, c["cost_per_1k_queries_usd_max"], "<="),
        ("infra_error_rate", len(errs) / max(len(errs) + len(rows), 1), c["infra_error_rate_max"], "<="),
    ]
    lines.append("\n## Launch criteria (evals/launch_criteria.json)")
    for name, val, bar, op in checks:
        ok = None if val is None else (val >= bar if op == ">=" else val <= bar)
        v = "n/a" if val is None else (f"{val:.3f}" if val < 10 else f"{val:.0f}")
        lines.append(f"  {'PASS' if ok else 'FAIL' if ok is False else ' -- '}  {name:36} {v:>8}  (bar {op} {bar})")
    lines.append("  Note: a PASS on a point estimate whose CI crosses the bar is not a confident pass.")

    text = "\n".join(lines)
    (d / "report.md").write_text(text + "\n")
    if not quiet:
        print(text)
    return {"metrics": m, "latency": lat, "cost_per_query": answer_cost / n}


def _count(it):
    out = defaultdict(int)
    for x in it:
        out[x] += 1
    return out


def compare(run_a, run_b):
    _, ca, ra, _ = load(run_a)
    _, cb, rb, _ = load(run_b)
    key = lambda r: (r["case_id"], r["rep"])  # noqa: E731
    A = {key(r): r for r in ra if "grade" in r}
    B = {key(r): r for r in rb if "grade" in r}
    shared = sorted(set(A) & set(B))
    print(f"# Compare  A={run_a}\n#          B={run_b}\n  paired on {len(shared)} shared (case, rep) pairs\n")
    diff = {k: (ca[k], cb[k]) for k in ca if ca.get(k) != cb.get(k) and k != "notes"}
    print(f"  config differences: {diff}\n")
    if not shared:
        return
    print("  metric                     A        B        B-A   [95% CI]          verdict")
    for name, f in [("correct", lambda r: r["grade"]["correct"]),
                    ("grounded", lambda r: r["grade"]["grounded"]),
                    ("abstained", lambda r: r["grade"]["abstained"]),
                    ("gold_retrieved", lambda r: r["checks"]["gold_retrieved"]),
                    ("voice_ok", lambda r: r["checks"]["voice_ok"])]:
        a = [float(f(A[k])) for k in shared]
        b = [float(f(B[k])) for k in shared]
        mean, lo, hi = paired_bootstrap(a, b)
        verdict = "B better" if lo > 0 else "B worse" if hi < 0 else "no detectable difference"
        print(f"  {name:22} {sum(a)/len(a):7.1%}  {sum(b)/len(b):7.1%}  {mean:+7.1%}   [{lo:+.1%}, {hi:+.1%}]   {verdict}")
    print("\n  latency (ms)               A p50   B p50     A p95   B p95")
    for key_ in ("ttft_ms", "first_text_ms", "time_to_first_word_ms", "e2e_ms"):
        la = latency_summary([A[k]["trace"]["timing"].get(key_) for k in shared])
        lb = latency_summary([B[k]["trace"]["timing"].get(key_) for k in shared])
        print(f"  {key_:24} {fmt_ms(la['p50'])}  {fmt_ms(lb['p50'])}    {fmt_ms(la['p95'])}  {fmt_ms(lb['p95'])}")
    cost_a = sum(A[k]["trace"]["cost_usd"] or 0 for k in shared) / len(shared)
    cost_b = sum(B[k]["trace"]["cost_usd"] or 0 for k in shared) / len(shared)
    print(f"\n  cost per 1k queries        ${cost_a * 1000:.2f}  ->  ${cost_b * 1000:.2f}")
    print("\n  Rule: a 'no detectable difference' is a real result. It means: don't claim a win; add cases or reps.")


def calibrate(run, n: int = 30, seed: int = 3):
    """Write a BLIND labeling sheet (judge's grade hidden, to avoid anchoring)."""
    d, _, rows, _ = load(run)
    graded = [r for r in rows if "grade" in r]
    rng = random.Random(seed)
    sample = rng.sample(graded, min(n, len(graded)))
    path = d / "calibration.csv"
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["case_id", "rep", "type", "question", "reference_answer", "assistant_answer", "human_correct (y/n)"])
        for r in sample:
            w.writerow([r["case_id"], r["rep"], r["type"], r["question"], r["reference_answer"], r["trace"]["spoken"], ""])
    print(f"wrote {path}\nFill in the last column with y/n (is the answer correct?), then run:\n"
          f"  python -m shopwise calibrate {d.name} --score")


def calibrate_score(run):
    d, _, rows, _ = load(run)
    by = {(r["case_id"], str(r["rep"])): r for r in rows if "grade" in r}
    human, judge_ = [], []
    disagreements = []
    for row in csv.DictReader(open(d / "calibration.csv")):
        h = row["human_correct (y/n)"].strip().lower()
        if h not in ("y", "n"):
            continue
        r = by[(row["case_id"], row["rep"])]
        human.append(h == "y")
        judge_.append(r["grade"]["correct"])
        if (h == "y") != r["grade"]["correct"]:
            disagreements.append((row["case_id"], h, r["grade"]["correct"], r["grade"]["rationale"]))
    if not human:
        print("no labels found yet")
        return
    agree = sum(a == b for a, b in zip(human, judge_)) / len(human)
    print(f"judge vs human on {len(human)} labels: agreement {agree:.0%}, Cohen's kappa {cohen_kappa(human, judge_):.2f}")
    print("  (aim for >= ~90% agreement on clear-cut cases before the judge steers decisions)")
    for cid, h, j, why in disagreements:
        print(f"  DISAGREE {cid}: human={h} judge={j} :: {why[:140]}")
