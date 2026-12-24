"""Step 4: build the eval set. This is the most PM-shaped part of the project.

Four case types, because "accuracy" alone hides everything interesting:
  spec          answer is in the product listing           -> tests spec retrieval + reading
  review        answer is in customer reviews              -> tests review retrieval + synthesis
  discovery     a need, not a product name ("I need a...") -> tests search-style retrieval
  unanswerable  plausible question whose answer is NOT in the data -> tests abstention.
                An eval with no "should say I don't know" cases rewards a model that
                bluffs. Both directions, always.

Ground-truth provenance: these gold answers are written by a model. That's fine for
bootstrapping but it means (a) every case carries `source`, (b) evidence quotes are
checked against the real data programmatically, and (c) you should hand-verify a sample
(`python -m shopwise verify`) before trusting a headline number.
"""
from __future__ import annotations

import collections
import json
import random
import re
from concurrent.futures import ThreadPoolExecutor
from typing import List, Literal

from pydantic import BaseModel

from .config import DATA_DIR, EVAL_DIR, EVALGEN_MODEL, cost_usd
from .index import product_chunks
from .retrieve import tokenize


class Case(BaseModel):
    type: Literal["spec", "review", "discovery", "unanswerable"]
    question: str
    reference_answer: str
    evidence: str  # verbatim quote from the data supporting the answer ("" for unanswerable)


class CaseBatch(BaseModel):
    cases: List[Case]


GEN_SYSTEM = """You write evaluation cases for a voice shopping assistant that answers customer questions using a store's product listings and customer reviews. You will be shown ONE product's listing and some of its reviews.

Write exactly four cases, one of each type:

1. "spec": a question a customer might ask out loud whose answer is stated in the LISTING (title, details, features, description, price). Prefer practical questions: compatibility, dimensions, what's included, capacity, power, model numbers it replaces.
2. "review": a question about real-world experience whose answer comes from the REVIEWS (noise, durability, ease of installation, fit, common problems). The reference answer should reflect what the reviews actually say, including disagreement between reviewers.
3. "discovery": a customer describes a NEED without naming the brand or the product title, such that this product is a strong match. Example: "I need a replacement drip pan for a GE electric stove". Use concrete details from the listing so the need is specific.
4. "unanswerable": a natural, specific question about THIS product whose answer is NOT anywhere in the listing or the reviews shown (check carefully). The reference answer is that the information isn't available.

Rules for questions:
- Spoken style: how a person talks to a smart speaker. Short. No full listing titles - refer to the product the way a person would (brand + product type, or a model/part number if that's how people identify it).
- For spec, review and unanswerable, the question must identify THIS product clearly enough that a search could find it (brand + type, or part number).
- Never put the answer in the question.

Rules for answers:
- reference_answer: one or two sentences, factual, what a correct answer must convey.
- evidence: a VERBATIM substring copied exactly from the listing or reviews below (character for character, 5-40 words) that supports the reference answer. For "unanswerable", evidence is the empty string."""


def product_text(p: dict, reviews: list[dict]) -> str:
    listing = "\n".join(t for _, t in product_chunks(p))
    revs = "\n\n".join(f"[review {i+1}, {r['rating']}/5] {r['title']}. {r['text']}" for i, r in enumerate(reviews))
    return f"=== LISTING ===\n{listing}\n\n=== REVIEWS ===\n{revs}"


def norm(s: str) -> str:
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


def generate_for_product(p, reviews):
    from .llm import parse

    resp = parse(
        model=EVALGEN_MODEL,
        max_tokens=8000,
        system=[{"type": "text", "text": GEN_SYSTEM, "cache_control": {"type": "ephemeral"}}],
        messages=[{"role": "user", "content": product_text(p, reviews)}],
        output_config={"effort": "medium"},
        output_format=CaseBatch,
    )
    usage = resp.usage.model_dump() if resp.usage else {}
    return resp.parsed_output, cost_usd(resp.model, usage) or 0.0


def main(n_products: int = 30, seed: int = 7, workers: int = 4):
    products = [json.loads(l) for l in open(DATA_DIR / "products.jsonl")]
    reviews = collections.defaultdict(list)
    for l in open(DATA_DIR / "reviews.jsonl"):
        r = json.loads(l)
        reviews[r["asin"]].append(r)
    eligible = [p for p in products if len(reviews[p["asin"]]) >= 4 and p.get("features")]
    rng = random.Random(seed)  # seeded: the same command always picks the same products
    picked = rng.sample(eligible, min(n_products, len(eligible)))

    EVAL_DIR.mkdir(exist_ok=True)
    out, dropped, total_cost = [], collections.Counter(), 0.0

    def work(p):
        return p, *generate_for_product(p, reviews[p["asin"]])

    with ThreadPoolExecutor(workers) as ex:
        for p, batch, c in ex.map(work, picked):
            total_cost += c
            source_text = norm(product_text(p, reviews[p["asin"]]))
            for case in batch.cases:
                # Programmatic check on the generator: is the evidence really in the data?
                if case.type != "unanswerable" and norm(case.evidence) not in source_text:
                    dropped["evidence_not_verbatim"] += 1
                    continue
                out.append({
                    "id": f"{case.type[:4]}-{p['asin']}",
                    "type": case.type,
                    "question": case.question,
                    "gold_asin": p["asin"],
                    "gold_title": p["title"],
                    "reference_answer": case.reference_answer,
                    "evidence": case.evidence,
                    "must_abstain": case.type == "unanswerable",
                    "source": f"generated:{EVALGEN_MODEL}",
                    "verified": None,
                })
            print(f"  {p['asin']}: {len(batch.cases)} cases  (running cost ${total_cost:.2f})", flush=True)

    path = EVAL_DIR / "cases.jsonl"
    with open(path, "w") as f:
        for c in sorted(out, key=lambda c: c["id"]):
            f.write(json.dumps(c) + "\n")
    print(f"\nwrote {len(out)} cases -> {path}   generation cost ${total_cost:.2f}")
    if dropped:
        print(f"dropped: {dict(dropped)}  <- if this is high, fix the generator prompt, don't hand-patch cases")
    audit(path)


def audit(path=None):
    """Tier-1 programmatic audit: run on every eval set, every time it changes."""
    path = path or EVAL_DIR / "cases.jsonl"
    cases = [json.loads(l) for l in open(path)]
    products = {json.loads(l)["asin"]: json.loads(l) for l in open(DATA_DIR / "products.jsonl")}
    print(f"\n== eval set audit: {path} ==")
    print(f"cases: {len(cases)}   by type: {dict(collections.Counter(c['type'] for c in cases))}")
    qs = collections.Counter(norm(c["question"]) for c in cases)
    print(f"exact-duplicate questions: {sum(v - 1 for v in qs.values() if v > 1)}")
    lens = sorted(len(c["question"].split()) for c in cases)
    print(f"question length (words): min {lens[0]}  median {lens[len(lens)//2]}  max {lens[-1]}")
    # Leakage-ish check: a question that pastes the listing title makes retrieval trivially easy.
    leaky = []
    for c in cases:
        t = set(tokenize(products[c["gold_asin"]]["title"]))
        q = set(tokenize(c["question"]))
        if t and len(q & t) / max(len(q), 1) > 0.7:
            leaky.append(c["id"])
    print(f"questions that mostly copy the product title: {len(leaky)} {leaky[:5]}")
    v = collections.Counter(str(c.get("verified")) for c in cases)
    print(f"human-verified: {v.get('True', 0)}  rejected: {v.get('False', 0)}  unreviewed: {v.get('None', 0)}")
    print(f"ground truth source: {dict(collections.Counter(c['source'] for c in cases))}")


def verify(n: int = 20, seed: int = 1):
    """Hand-check a stratified sample. 15 minutes here is worth more than any metric."""
    path = EVAL_DIR / "cases.jsonl"
    cases = [json.loads(l) for l in open(path)]
    todo = [c for c in cases if c.get("verified") is None]
    rng = random.Random(seed)
    by_type = collections.defaultdict(list)
    for c in todo:
        by_type[c["type"]].append(c)
    sample = []
    while len(sample) < n and any(by_type.values()):
        for t in sorted(by_type):
            if by_type[t] and len(sample) < n:
                sample.append(by_type[t].pop(rng.randrange(len(by_type[t]))))
    print("For each case: y = gold answer is right, n = wrong/ambiguous (case gets excluded), s = skip, q = quit\n")
    for i, c in enumerate(sample, 1):
        print(f"[{i}/{len(sample)}] {c['id']}  ({c['type']})\n  product : {c['gold_title'][:110]}\n"
              f"  question: {c['question']}\n  gold    : {c['reference_answer']}\n  evidence: {c['evidence'] or '-'}")
        a = input("  correct? [y/n/s/q] ").strip().lower()
        if a == "q":
            break
        if a in ("y", "n"):
            c["verified"] = a == "y"
        print()
    with open(path, "w") as f:
        for c in cases:
            f.write(json.dumps(c) + "\n")
    audit(path)
