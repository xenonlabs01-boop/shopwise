"""Export eval runs into console/data.json for the visual Lab Console page.

python -m shopwise.export_console [run ...]   (default: every run in runs/)
"""
from __future__ import annotations

import json
import re
import sys

from .config import EVAL_DIR, ROOT, RUNS_DIR, cost_usd
from .metrics import latency_summary, wilson

OUT = ROOT / "console" / "data.json"

# Cases a human (or Claude, reading the evidence) flagged as having a doubtful gold answer.
GOLD_DOUBTS = {
    "spec-B01N8PKDEZ": "Gold says 'dishwasher safe', but the listing actually reads 'Machine Wash, Hand Wash Only'.",
}


def norm(s):
    return re.sub(r"[^a-z0-9]+", " ", (s or "").lower()).strip()


def cause(r, evidence_seen):
    if r["status"] != "ok":
        return r["status"]
    g = r["grade"]
    if g["correct"]:
        return "correct"
    if r["case_id"] in GOLD_DOUBTS:
        return "bad_gold"
    if r["must_abstain"]:
        return "bluffed"
    if not r["checks"]["gold_retrieved"]:
        return "search_missed_product"
    if evidence_seen is False:
        return "search_missed_evidence"
    return "model_error"


def export_run(run_dir, cases):
    cfg = json.loads((run_dir / "config.json").read_text())
    rows = [json.loads(l) for l in open(run_dir / "results.jsonl")]
    rows.sort(key=lambda r: (r["case_id"], r["rep"]))
    out_rows = []
    for r in rows:
        t = r["trace"]
        case = cases.get(r["case_id"], {})
        ev = norm(case.get("evidence"))
        ctx = norm(" ".join(t["context"].values()))
        evidence_seen = (ev in ctx) if ev else None
        c = cause(r, evidence_seen)
        out_rows.append({
            "id": r["case_id"], "type": r["type"], "q": r["question"], "ref": r["reference_answer"],
            "evidence": case.get("evidence", ""), "gold_title": case.get("gold_title", ""),
            "answer": t["spoken"], "sources": t["sources"],
            "grade": r.get("grade"), "checks": r["checks"], "evidence_seen": evidence_seen,
            "cause": c, "gold_doubt": GOLD_DOUBTS.get(r["case_id"]),
            "retrieved": [{**h, "gold": h["asin"] == r["gold_asin"],
                           "text": t["context"][h["chunk_id"]][:420]} for h in t["retrieved"]],
            "timing": t["timing"], "usage": t["usage"], "cost": t["cost_usd"],
        })
    graded = [x for x in out_rows if x["grade"]]
    ans = [x for x in graded if x["type"] != "unanswerable"]
    una = [x for x in graded if x["type"] == "unanswerable"]

    def rate(xs, f):
        k = sum(1 for x in xs if f(x))
        p, lo, hi = wilson(k, len(xs))
        return {"k": k, "n": len(xs), "p": p, "lo": lo, "hi": hi}

    by_type = {}
    for t in ("spec", "review", "discovery", "unanswerable"):
        xs = [x for x in graded if x["type"] == t]
        by_type[t] = {"correct": rate(xs, lambda x: x["grade"]["correct"]),
                      "gold_retrieved": rate(xs, lambda x: x["checks"]["gold_retrieved"]),
                      "evidence_seen": rate([x for x in xs if x["evidence_seen"] is not None],
                                            lambda x: x["evidence_seen"])}
    tot = {k: sum(x["usage"][k] for x in out_rows) for k in out_rows[0]["usage"]}
    n = len(out_rows)
    judge_cost = sum((r.get("judge") or {}).get("judge_cost_usd") or 0 for r in rows)
    return {
        "name": run_dir.name, "config": cfg,
        "summary": {
            "n": n,
            "answerable_correct": rate(ans, lambda x: x["grade"]["correct"]),
            "bluff_on_unanswerable": rate(una, lambda x: not x["grade"]["abstained"]),
            "over_abstain": rate(ans, lambda x: x["grade"]["abstained"]),
            "grounded": rate(graded, lambda x: x["grade"]["grounded"]),
            "voice_ok": rate(out_rows, lambda x: x["checks"]["voice_ok"]),
            "gold_retrieved": rate(ans, lambda x: x["checks"]["gold_retrieved"]),
            "evidence_seen": rate([x for x in ans if x["evidence_seen"] is not None], lambda x: x["evidence_seen"]),
            "by_type": by_type,
            "latency": {k: latency_summary([x["timing"].get(k) for x in out_rows])
                        for k in ("retrieval_ms", "ttft_ms", "first_text_ms", "time_to_first_word_ms", "e2e_ms")},
            "tokens_per_query": {k: v / n for k, v in tot.items()},
            "cost_per_1k": sum(x["cost"] or 0 for x in out_rows) / n * 1000,
            "cost_per_1k_no_cache": cost_usd(cfg["model"], {
                "input_tokens": tot["input_tokens"] + tot["cache_read_input_tokens"] + tot["cache_creation_input_tokens"],
                "output_tokens": tot["output_tokens"]}) / n * 1000,
            "judge_cost": judge_cost,
            "causes": {c: sum(1 for x in out_rows if x["cause"] == c) for c in {x["cause"] for x in out_rows}},
        },
        "rows": out_rows,
    }


def main(argv=None):
    names = (argv if argv is not None else sys.argv[1:]) or sorted(
        p.name for p in RUNS_DIR.iterdir() if (p / "results.jsonl").exists())
    cases = {c["id"]: c for c in map(json.loads, open(EVAL_DIR / "cases.jsonl"))}
    runs = [export_run(RUNS_DIR / n, cases) for n in names]
    crit = json.loads((EVAL_DIR / "launch_criteria.json").read_text())
    OUT.parent.mkdir(exist_ok=True)
    OUT.write_text(json.dumps({"runs": runs, "criteria": crit, "n_cases": len(cases)}, separators=(",", ":")))
    print(f"wrote {OUT} ({OUT.stat().st_size // 1024} KB, {len(runs)} runs)")


if __name__ == "__main__":
    main()
