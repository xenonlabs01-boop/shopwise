"""python -m shopwise <command>   (run with no command for the list)"""
from __future__ import annotations

import argparse
import sys

from .config import RAGConfig


def add_cfg(p):
    d = RAGConfig()
    p.add_argument("--model", default=d.model)
    p.add_argument("--retriever", default=d.retriever, choices=["bm25", "dense", "hybrid"])
    p.add_argument("--k", type=int, default=d.k)
    p.add_argument("--max-per-product", type=int, default=d.max_chunks_per_product)
    p.add_argument("--no-cache", action="store_true", help="disable prompt caching")
    p.add_argument("--effort", default=d.effort, choices=["low", "medium", "high", "xhigh", "max"])
    p.add_argument("--mock", action="store_true", help="fake LLM, no API calls, no cost")
    p.add_argument("--yes", action="store_true", help="skip the spend confirmation")


def cfg_from(a) -> RAGConfig:
    return RAGConfig(model=a.model, retriever=a.retriever, k=a.k, max_chunks_per_product=a.max_per_product,
                     caching=not a.no_cache, effort=a.effort, mock=a.mock)


def main(argv=None):
    ap = argparse.ArgumentParser(prog="python -m shopwise")
    sub = ap.add_subparsers(dest="cmd")

    sub.add_parser("ingest", help="download + filter the Amazon catalog and reviews")
    sub.add_parser("index", help="chunk + embed + build indexes")

    p = sub.add_parser("ask", help="ask one question, see the full trace")
    p.add_argument("question")
    add_cfg(p)
    p = sub.add_parser("chat", help="multi-turn voice-style chat in the terminal")
    add_cfg(p)

    p = sub.add_parser("gen-evals", help="generate eval cases from real products (paid)")
    p.add_argument("--products", type=int, default=30)
    p.add_argument("--yes", action="store_true")
    sub.add_parser("audit-evals", help="programmatic audit of the eval set (free)")
    p = sub.add_parser("verify", help="hand-verify a sample of eval cases")
    p.add_argument("--n", type=int, default=20)

    sub.add_parser("retrieval-eval", help="hit@k / MRR for bm25 vs dense vs hybrid (free)")

    p = sub.add_parser("eval", help="full eval run: answer + judge every case")
    add_cfg(p)
    p.add_argument("--name")
    p.add_argument("--n", type=int, help="limit to n cases (stratified by type)")
    p.add_argument("--reps", type=int, default=1)
    p.add_argument("--concurrency", type=int, default=4)
    p.add_argument("--types", nargs="*")
    p.add_argument("--no-judge", action="store_true")

    p = sub.add_parser("judge-selftest", help="does the judge grade known answers correctly? (paid)")
    p.add_argument("--n", type=int, default=12)
    p.add_argument("--yes", action="store_true")

    p = sub.add_parser("report", help="re-print a run's report")
    p.add_argument("run")
    p = sub.add_parser("compare", help="paired comparison of two runs")
    p.add_argument("run_a")
    p.add_argument("run_b")
    p = sub.add_parser("calibrate", help="judge-vs-human agreement")
    p.add_argument("run")
    p.add_argument("--n", type=int, default=30)
    p.add_argument("--score", action="store_true")

    p = sub.add_parser("cache-bench", help="A/B prompt caching on vs off")
    add_cfg(p)
    p.add_argument("--n", type=int, default=20)
    p = sub.add_parser("multiturn-demo", help="watch cache reads grow over a conversation")
    add_cfg(p)
    p = sub.add_parser("load-test", help="latency percentiles under concurrency")
    add_cfg(p)
    p.add_argument("--levels", type=int, nargs="*", default=[1, 4, 8])
    p.add_argument("--per-level", type=int, default=24)

    a = ap.parse_args(argv)
    if a.cmd is None:
        ap.print_help()
        return

    if a.cmd == "ingest":
        from .ingest import main as m
        m([])
    elif a.cmd == "index":
        from .index import main as m
        m([])
    elif a.cmd == "ask":
        import json
        from .assistant import answer
        from .retrieve import Retriever
        t = answer(a.question, Retriever(), cfg_from(a))
        t.pop("_messages_out")
        ctx = t.pop("context")
        print(json.dumps(t, indent=2))
        print("\n--- retrieved context (what the model saw) ---")
        for cid, txt in ctx.items():
            print(f"[{cid}] {txt[:220]}{'...' if len(txt) > 220 else ''}\n")
        print(f">>> {t['spoken']}")
    elif a.cmd == "chat":
        from .assistant import chat
        chat(cfg_from(a))
    elif a.cmd == "gen-evals":
        from .run_eval import confirm_spend
        from .config import EVALGEN_MODEL
        per = 0.06 if "opus" in EVALGEN_MODEL else 0.03 if "sonnet" in EVALGEN_MODEL else 0.003
        confirm_spend(a.products, per, a.yes, f"eval-set generation with {EVALGEN_MODEL}")
        from .evalset import main as m
        m(n_products=a.products)
    elif a.cmd == "audit-evals":
        from .evalset import audit
        audit()
    elif a.cmd == "verify":
        from .evalset import verify
        verify(a.n)
    elif a.cmd == "retrieval-eval":
        from .bench import retrieval_eval
        retrieval_eval()
    elif a.cmd == "eval":
        from .run_eval import run
        run(cfg_from(a), name=a.name, n=a.n, reps=a.reps, concurrency=a.concurrency,
            types=a.types, do_judge=not a.no_judge, yes=a.yes)
    elif a.cmd == "judge-selftest":
        from .run_eval import judge_selftest
        judge_selftest(a.n, a.yes)
    elif a.cmd == "report":
        from .report import summarize
        summarize(a.run)
    elif a.cmd == "compare":
        from .report import compare
        compare(a.run_a, a.run_b)
    elif a.cmd == "calibrate":
        from .report import calibrate, calibrate_score
        (calibrate_score(a.run) if a.score else calibrate(a.run, a.n))
    elif a.cmd == "cache-bench":
        from .bench import cache_bench
        cache_bench(cfg_from(a), a.n, a.yes)
    elif a.cmd == "multiturn-demo":
        from .bench import multiturn_demo
        multiturn_demo(cfg_from(a), a.yes)
    elif a.cmd == "load-test":
        from .bench import load_test
        load_test(cfg_from(a), tuple(a.levels), a.per_level, a.yes)


if __name__ == "__main__":
    sys.exit(main())
