"""Step 1: pull a realistic product catalog + reviews from the Amazon Reviews 2023 dataset.

Source: McAuley Lab, "Bridging Language and Items for Retrieval and Recommendation" (2024)
https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023

We stream the raw JSONL (nothing big is written to disk) and keep:
  * the N most-reviewed products in one category (default: Appliances)
  * up to K of the most helpful, substantive reviews per kept product

PM note: the catalog is real and messy - missing prices, marketing-speak features,
inconsistent "details" keys. That mess is the point: it's what makes retrieval hard.
"""
from __future__ import annotations

import argparse
import heapq
import io
import json
import re
import time
import urllib.request

from .config import DATA_DIR

BASE = "https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/main/raw"
TAG_RE = re.compile(r"<[^>]+>")


def stream_jsonl(url: str):
    req = urllib.request.Request(url, headers={"User-Agent": "shopwise-learning-project"})
    with urllib.request.urlopen(req, timeout=60) as resp:
        for line in io.TextIOWrapper(resp, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)


def clean(text: str) -> str:
    text = TAG_RE.sub(" ", text or "")
    return re.sub(r"\s+", " ", text).strip()


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--category", default="Appliances")
    ap.add_argument("--products", type=int, default=1500)
    ap.add_argument("--reviews-per-product", type=int, default=12)
    args = ap.parse_args(argv)
    DATA_DIR.mkdir(parents=True, exist_ok=True)

    # ---- products -------------------------------------------------------
    t0 = time.time()
    top: list[tuple[int, str, dict]] = []  # min-heap on rating_number
    seen = 0
    for p in stream_jsonl(f"{BASE}/meta_categories/meta_{args.category}.jsonl"):
        seen += 1
        if not p.get("title") or not p.get("parent_asin"):
            continue
        n = p.get("rating_number") or 0
        item = (n, p["parent_asin"], p)
        if len(top) < args.products:
            heapq.heappush(top, item)
        elif n > top[0][0]:
            heapq.heapreplace(top, item)
        if seen % 20000 == 0:
            print(f"  meta: scanned {seen:,} products ({time.time() - t0:.0f}s)", flush=True)

    products = {}
    for n, asin, p in sorted(top, reverse=True):
        products[asin] = {
            "asin": asin,
            "title": clean(p["title"]),
            "store": p.get("store"),
            "price": p.get("price"),
            "average_rating": p.get("average_rating"),
            "rating_count": n,
            "categories": p.get("categories") or [],
            "features": [clean(f) for f in p.get("features") or [] if clean(f)],
            "description": clean(" ".join(p.get("description") or [])),
            "details": {k: v for k, v in sorted((p.get("details") or {}).items()) if isinstance(v, (str, int, float))},
        }
    print(f"kept {len(products):,} of {seen:,} products ({time.time() - t0:.0f}s)")

    # ---- reviews --------------------------------------------------------
    t1 = time.time()
    keep: dict[str, list] = {a: [] for a in products}
    scanned = 0
    for r in stream_jsonl(f"{BASE}/review_categories/{args.category}.jsonl"):
        scanned += 1
        if scanned % 500000 == 0:
            print(f"  reviews: scanned {scanned:,} ({time.time() - t1:.0f}s)", flush=True)
        bucket = keep.get(r.get("parent_asin"))
        if bucket is None:
            continue
        text = clean(r.get("text"))
        if len(text) < 80:
            continue
        score = (r.get("helpful_vote") or 0, min(len(text), 1500))
        rec = {
            "review_id": f"{r['parent_asin']}-{r['user_id'][:10]}-{r['timestamp']}",
            "asin": r["parent_asin"],
            "rating": r.get("rating"),
            "title": clean(r.get("title")),
            "text": text[:2500],
            "helpful_votes": r.get("helpful_vote") or 0,
            "verified": bool(r.get("verified_purchase")),
        }
        item = (score, rec["review_id"], rec)
        if len(bucket) < args.reviews_per_product:
            heapq.heappush(bucket, item)
        elif score > bucket[0][0]:
            heapq.heapreplace(bucket, item)

    n_reviews = 0
    with open(DATA_DIR / "reviews.jsonl", "w") as f:
        for asin in products:
            for _, _, rec in sorted(keep[asin], reverse=True):
                f.write(json.dumps(rec) + "\n")
                n_reviews += 1
    with open(DATA_DIR / "products.jsonl", "w") as f:
        for p in products.values():
            p["review_count_kept"] = len(keep[p["asin"]])
            f.write(json.dumps(p) + "\n")
    print(f"kept {n_reviews:,} reviews of {scanned:,} scanned ({time.time() - t1:.0f}s)")
    print(f"wrote {DATA_DIR/'products.jsonl'} and {DATA_DIR/'reviews.jsonl'}")


if __name__ == "__main__":
    main()
