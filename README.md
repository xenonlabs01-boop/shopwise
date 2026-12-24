# ShopWise: learn RAG, evals, prompt caching and p95s by shipping a voice shopping assistant

You're the PM for a smart-speaker shopping assistant. A customer standing in front of a broken
dryer says *"does this vent kit fit a Whirlpool dryer?"* and has to get a correct, short, spoken answer
before they lose patience. Your job is to decide whether it's ready to launch, and to back that
decision with numbers that would hold up in a review.

The data is real: the 1,500 most-reviewed products in the **Appliances** category of the
[Amazon Reviews 2023](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023) dataset,
plus 15,888 of their most helpful reviews, filtered from 2.1M. That works out to 24k chunks of
messy listings, marketing bullets, part numbers and opinionated reviews.

```
 customer question
        │
        ▼
 ┌─────────────┐   BM25 (keywords, part numbers)  ┐
 │  retrieve   │   dense embeddings (meaning)     ├─ fused with RRF → top-k chunks
 └─────────────┘                                  ┘
        │
        ▼
 ┌─────────────────────────────────────────────────────────┐
 │ Claude   [system prompt: frozen, CACHED] [docs + question]│ ← streamed + timed
 └─────────────────────────────────────────────────────────┘
        │
        ▼
 <spoken>answer</spoken> <sources>chunk ids</sources>
        │
        ▼
 eval: code checks + LLM judge → quality CIs, p50/p95/p99, $/1k queries, launch PASS/FAIL
```

## Setup

```bash
cd shopwise
uv venv --python 3.12 && uv pip install anthropic openai fastembed rank-bm25 numpy pydantic
export ANTHROPIC_API_KEY=sk-ant-...        # from console.anthropic.com - answers, judge, eval generation
export OPENAI_API_KEY=sk-...               # from platform.openai.com - embeddings only
source .venv/bin/activate

python -m shopwise ingest     # ~3 min, streams 1.2 GB, keeps ~30 MB
python -m shopwise index      # ~2-4 min; embeds 24k chunks (~4.2M tokens) with OpenAI text-embedding-3-small, ~$0.08
```

Embeddings: `index` defaults to OpenAI's `text-embedding-3-small`. For a free, offline build, use
`SHOPWISE_EMBED_PROVIDER=local python -m shopwise index` (runs `bge-small` on your CPU; needs an idle
machine). The index records which model built it, and queries always use that same model. Until
embeddings exist, use `--retriever bm25`. An interrupted `index` resumes where it stopped.

Every paid command prints a cost estimate and asks first. Add `--mock` to any command that calls
the model to run the whole pipeline with a fake LLM for $0.

Running every lab once costs roughly **$5-10**: about $2 to generate the eval set and $2-4 per full
eval run with the default Opus 5.5. The actual cost always prints from real API usage.

---

## The labs

Do them in order. Each ends with **PM questions**. Write your answers down, because they're your
interview stories.

### Lab 1: Meet the system (10 min, ~$0.10)

```bash
python -m shopwise ask "does the GE MWF water filter reduce lead?"
python -m shopwise chat
```

`ask` prints the full trace: what was retrieved, the tokens, the cost, and four different timings.
Look closely at the timings:

| field | means |
|---|---|
| `ttft_ms` | time to the first streamed token of **any** kind. On Opus 5.5 thinking is always on, so this is usually a thinking token the customer never hears |
| `first_text_ms` | time to the first **spoken** word from the model, i.e. TTFT + thinking |
| `time_to_first_word_ms` | retrieval + `first_text_ms`. What the customer actually waits through (a real device adds speech-to-text and text-to-speech on top) |
| `e2e_ms` | the whole response |

**PM questions:** When an engineer tells you "TTFT is 600 ms", which of these do they mean? Which one
belongs in the launch criteria for a voice product, and why?

### Lab 2: Retrieval is the ceiling (20 min, free)

```bash
python -m shopwise retrieval-eval
```

This prints hit@k and MRR for BM25 vs dense vs hybrid, by question type. No LLM is involved, so
it's free and instant. **If the right product never reaches the model, no prompt can save the answer.**

Exercises:
1. Which retriever wins on `spec` questions (part numbers)? Which on `review` questions ("is it loud")? Why?
2. Open [shopwise/index.py](shopwise/index.py) and change `CHUNK_CHARS` from 900 to 400, then to 2000.
   Re-run `index` and `retrieval-eval`. What happened to hit@3 and hit@8?
3. Remove the contextual header (the product title prefix) from review chunks. Watch review recall collapse.
4. Look at `retrieval_ms` p50 vs p95 for `bm25` vs `dense`. The dense path makes a network call to the
   embedding API on every question. That's a latency cost, plus a vendor in your request path that can go down.

**PM questions:** Retrieval at k=15 finds the product 95% of the time and k=5 finds it 85% of the
time. What does raising k cost you? (Hint: tokens per query → $ and latency. Measure it in Lab 6.)

### Lab 3: Build an eval set you'd bet on (45 min, ~$2)

```bash
python -m shopwise gen-evals --products 30      # 4 cases per product: spec / review / discovery / unanswerable
python -m shopwise audit-evals                  # duplicates, balance, title-copying, provenance
python -m shopwise verify --n 20                # YOU check 20 gold answers by hand
```

Things to notice in [shopwise/evalset.py](shopwise/evalset.py):
- **Unanswerable cases exist.** Without them, a model that bluffs scores perfectly. Every eval needs both directions.
- **The gold answers came from a model.** Each case records `source`, evidence quotes are checked
  verbatim against the data (cases that fail are dropped and counted), and you hand-verify a sample.
  Rejected cases are excluded from every run.
- If many cases get dropped, the fix is the generator prompt, not hand-patching cases.

**PM questions:** How many cases do you need? With 120 cases, a pass rate of 85% has a 95% CI of
about ±6 points. If the change you care about is +3 points, can this eval detect it? (See
`wilson()` in [shopwise/metrics.py](shopwise/metrics.py).)

### Lab 4: Don't trust the judge until it earns it (30 min, ~$1)

```bash
python -m shopwise judge-selftest               # oracle / null / swapped answers: grades we KNOW
python -m shopwise eval --n 40 --name baseline  # first real run
python -m shopwise calibrate baseline           # writes a BLIND csv - you grade 30 answers
python -m shopwise calibrate baseline --score   # judge-vs-you agreement + Cohen's kappa
```

The judge ([shopwise/judge.py](shopwise/judge.py)) grades three separate booleans (correct,
abstained, grounded), not one fuzzy score. It's a different model from the one under test, and it
treats the answer as untrusted data. Below ~90% agreement with you, its numbers shouldn't steer
decisions. Fix the judge prompt first.

**PM questions:** Where did you and the judge disagree? Was the judge wrong, or the rubric unclear?
(Usually the rubric.)

### Lab 5: Read a report like an owner (30 min, ~$3)

```bash
python -m shopwise eval --name baseline         # resumes and completes the full set
python -m shopwise report baseline
```

Work through the report section by section:
- **Every rate carries a confidence interval.** "86% [79-91%]" is the honest version of "86%".
- **Wrong answers are split into retrieval misses vs generation misses.** This decides whose
  sprint the fix goes in: search, or prompt/model.
- **`false_answer_on_unanswerable`** is the hallucination rate that matters, and
  **`over_abstain_on_answerable`** is its mirror image. Pushing one down pushes the other up, and
  choosing the trade-off is a product call.
- **Infra errors are listed separately**, never scored as wrong answers.
- **Launch criteria** come from [evals/launch_criteria.json](evals/launch_criteria.json). Those are
  *your* numbers, so edit them and defend them.

### Lab 6: Prompt caching, measured (30 min, ~$1.50)

```bash
python -m shopwise cache-bench --n 20
python -m shopwise multiturn-demo
```

Caching is a **prefix match** over `tools → system → messages`
([shopwise/prompts.py](shopwise/prompts.py) explains the layout). On Opus 5.5, cached reads bill at
5% of the input price and writes at 125%.

Exercises:
1. In `cache-bench`, what share of the prompt is cacheable? Retrieved documents change every
   query, so single-turn savings are capped by the system prompt's share. Compute the saving per
   1M queries anyway.
2. `multiturn-demo`: turn 5 re-reads turns 1-4 from cache. Compare the conversation totals with caching on and off.
3. **Break it on purpose.** Add `f"Current time: {time.time()}"` to the top of `SYSTEM_PROMPT` and
   re-run `cache-bench`. `cache_read` drops to 0, nothing errors, and the bill just goes up. This is
   the most common caching bug in production. How would you monitor for it?

**PM questions:** When is caching *not* worth it? (Prefix below the minimum, traffic gaps longer
than the TTL, or a prefix that varies per user.)

### Lab 7: p50 is a lie your users don't experience (40 min, ~$2)

```bash
python -m shopwise load-test --levels 1 4 8 --per-level 24
python -m shopwise eval --name effort-medium --effort medium --n 40
python -m shopwise compare baseline effort-medium
```

- **Why p95/p99?** At 1M queries a day, p99 is 10,000 customers a day. Tails come from thinking
  length variance, queueing under load, retries after 429s, and long outputs.
- **How many samples before a percentile means anything?** About 20 for p50, 200 for p95 and 1,000
  for p99. The report flags unreliable percentiles. With 40 requests your "p99" is just the max.
- **Effort is a latency lever.** It trades thinking time (latency + output tokens) against quality.
  `compare` tells you whether a quality change is real (paired bootstrap CI) or noise.

**PM questions:** Your p95 time-to-first-word is 3.4 s against a 3.0 s target. List the levers in
order of cost: smaller k, lower effort, caching, a faster model, fast mode, streaming the first
sentence to speech early. Which ones risk quality? How would you prove each one doesn't hurt?

### Lab 8: Make the call (30 min)

Use `compare` across your runs (e.g. `--retriever bm25` vs `hybrid`, `--k 5` vs `--k 12`, and
`--model claude-sonnet-5-5` if you want to test a cheaper model) to pick a launch config. Then write
a one-page decision memo with:

1. **Recommendation**: ship / don't ship / ship with guardrails
2. **Evidence**: quality with CIs, hallucination rate on unanswerable cases, p95 first-word latency, $/1k queries
3. **Known gaps**: what the eval doesn't cover (multi-turn, speech recognition errors, out-of-catalog products, real traffic mix)
4. **What you'll monitor after launch**: cache hit rate, p95, abstention rate, thumbs-down rate

---

## Cheat sheet: metric → decision it drives

| Metric | Where | Decision it drives |
|---|---|---|
| hit@k, MRR | `retrieval-eval` | chunking, retriever choice, k |
| retrieval miss vs generation miss | `report` | whose roadmap the fix goes on |
| correct rate + CI | `report` | launch readiness; whether a change is real |
| false-answer rate on unanswerable | `report` | trust / hallucination risk |
| over-abstain rate | `report` | helpfulness; the other side of the trade-off |
| grounded rate | `report` | can every claim be traced to a source? (legal/trust) |
| judge-human agreement | `calibrate` | whether to believe any of the above |
| cache read share | `report`, `cache-bench` | prompt layout; spotting silent cost regressions |
| $/1k queries | `report` | unit economics; model choice |
| p50 / p95 / p99 time-to-first-word | `report`, `load-test` | SLOs; latency levers |
| infra error rate | `report` | capacity, rate limits, retries |

## Project map

| file | what it teaches |
|---|---|
| [shopwise/ingest.py](shopwise/ingest.py) | real data is messy; streaming a large dataset |
| [shopwise/index.py](shopwise/index.py) | chunking, contextual headers, embeddings |
| [shopwise/retrieve.py](shopwise/retrieve.py) | BM25 vs dense vs hybrid (RRF) |
| [shopwise/prompts.py](shopwise/prompts.py) | grounding rules, voice style, cache-friendly layout |
| [shopwise/llm.py](shopwise/llm.py) | streaming, TTFT vs first visible text, usage accounting, refusal fallback |
| [shopwise/evalset.py](shopwise/evalset.py) | case design, provenance, programmatic audit, human verification |
| [shopwise/judge.py](shopwise/judge.py) | LLM-as-judge done carefully; code checks |
| [shopwise/run_eval.py](shopwise/run_eval.py) | harness hygiene: errors vs failures, resumability, cache warm-up |
| [shopwise/metrics.py](shopwise/metrics.py) | percentiles, Wilson CIs, paired bootstrap, kappa |
| [shopwise/report.py](shopwise/report.py) | turning rows into a launch decision |
| [shopwise/bench.py](shopwise/bench.py) | one-variable experiments: caching, load, retrieval |

Models: Claude Opus 5.5 answers (`--model` to change), Claude Sonnet 5.5 judges
(`SHOPWISE_JUDGE_MODEL`), and Opus 5.5 writes the eval cases (`SHOPWISE_EVALGEN_MODEL`). Requests to
Opus 5.5 / Sonnet 5.5 enable the server-side refusal fallback (`fallbacks: "default"`), so a
safety decline is retried on a fallback model instead of failing; `served_model` and `fallback_ran`
in every trace show when that happened.
