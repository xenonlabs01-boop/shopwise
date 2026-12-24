"""Step 2: chunk the catalog + reviews and build two indexes (BM25 keyword, dense vector).

Chunking decisions worth noticing (each one is an experiment you can run):
  * Every chunk starts with the product title ("contextual header"). A review that says
    "it's loud" is useless to retrieval unless the chunk also says *what* is loud.
  * Specs and reviews are separate chunk kinds, so the eval can tell you whether a miss
    was a spec-retrieval problem or a review-retrieval problem.
  * CHUNK_CHARS controls size. Small chunks = precise but fragmented; big = more context
    per slot but fewer distinct products fit in k.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import time

import numpy as np

from .config import DATA_DIR, EMBED_PROVIDER, INDEX_DIR
from .embed import make

CHUNK_CHARS = 900


def short_title(t: str, n: int = 90) -> str:
    return t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + "..."


def windows(text: str, size: int, overlap_words: int = 15):
    buf, chars, fresh = [], 0, 0
    for w in text.split():
        buf.append(w)
        chars += len(w) + 1
        fresh += 1
        if chars >= size:
            yield " ".join(buf)
            buf = buf[-overlap_words:]  # overlap so a fact split across a boundary survives
            chars, fresh = sum(len(x) + 1 for x in buf), 0
    if fresh:
        yield " ".join(buf)


def product_chunks(p: dict):
    head = f"Product: {p['title']}\nASIN: {p['asin']}"
    price = f"${p['price']}" if p.get("price") else "not listed"
    summary = [
        head,
        f"Brand/store: {p.get('store') or 'unknown'} | Price: {price} | "
        f"Rating: {p.get('average_rating')} from {p.get('rating_count')} ratings",
    ]
    if p.get("categories"):
        summary.append("Category: " + " > ".join(p["categories"]))
    if p.get("details"):
        summary.append("Details: " + "; ".join(f"{k}: {v}" for k, v in p["details"].items()))
    yield "spec", "\n".join(summary)[: CHUNK_CHARS * 2]

    body = " ".join(p.get("features") or [])
    if p.get("description"):
        body += " Description: " + p["description"]
    for w in windows(body, CHUNK_CHARS):
        yield "spec", f"{head}\nFeatures: {w}"


def review_chunks(p: dict, r: dict):
    head = f"Customer review of: {short_title(p['title'])} (ASIN {p['asin']})\n" \
           f"Rating: {r['rating']}/5 | Helpful votes: {r['helpful_votes']} | " \
           f"{'Verified purchase' if r['verified'] else 'Unverified'}\n"
    text = f"{r['title']}. {r['text']}" if r.get("title") else r["text"]
    for w in windows(text, CHUNK_CHARS):
        yield "review", head + w


def build_chunks():
    products = [json.loads(l) for l in open(DATA_DIR / "products.jsonl")]
    by_asin = {p["asin"]: p for p in products}
    chunks = []

    def add(asin, kind, text, src):
        chunks.append({"chunk_id": f"c{len(chunks):06d}", "asin": asin, "kind": kind,
                       "source_id": src, "text": text})

    for p in products:
        for kind, text in product_chunks(p):
            add(p["asin"], kind, text, p["asin"])
    for line in open(DATA_DIR / "reviews.jsonl"):
        r = json.loads(line)
        p = by_asin.get(r["asin"])
        if p:
            for kind, text in review_chunks(p, r):
                add(p["asin"], kind, text, r["review_id"])
    return chunks


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default=EMBED_PROVIDER, choices=["openai", "local"])
    ap.add_argument("--skip-embed", action="store_true", help="chunks only; just --retriever bm25 works")
    args = ap.parse_args(argv)

    INDEX_DIR.mkdir(parents=True, exist_ok=True)
    chunks = build_chunks()
    n_spec = sum(c["kind"] == "spec" for c in chunks)
    print(f"{len(chunks):,} chunks ({n_spec:,} spec, {len(chunks) - n_spec:,} review)")
    with open(INDEX_DIR / "chunks.jsonl", "w") as f:
        for c in chunks:
            f.write(json.dumps(c) + "\n")
    if args.skip_embed:
        print("skipped embeddings: only --retriever bm25 will work until you run `index` again")
        return

    embedder = make(args.provider)
    # Embed in shards so an interrupted run resumes where it stopped. Shards are keyed by
    # embedder + chunk content, so changing either one can never mix old and new vectors.
    digest = hashlib.sha256("".join(c["text"] for c in chunks).encode()).hexdigest()[:12]
    parts = INDEX_DIR / "emb_parts" / f"{embedder.name.replace(':', '_').replace('/', '_')}-{digest}"
    parts.mkdir(parents=True, exist_ok=True)
    shard = 1024
    n_shards = (len(chunks) + shard - 1) // shard
    t0, done_now = time.time(), 0
    for s in range(n_shards):
        f = parts / f"{s:04d}.npy"
        if f.exists():
            continue
        batch = [c["text"] for c in chunks[s * shard:(s + 1) * shard]]
        np.save(f, embedder.embed_documents(batch))
        done_now += len(batch)
        rate = done_now / (time.time() - t0)
        left = sum(1 for x in range(s + 1, n_shards) if not (parts / f"{x:04d}.npy").exists()) * shard
        print(f"  shard {s + 1}/{n_shards}  {rate:,.0f} chunks/s  ~{left / rate / 60:.1f} min left", flush=True)
    vecs = np.concatenate([np.load(parts / f"{s:04d}.npy") for s in range(n_shards)])
    assert len(vecs) == len(chunks), "shard/chunk mismatch - delete data/index/emb_parts and re-run"
    np.save(INDEX_DIR / "embeddings.npy", vecs)
    (INDEX_DIR / "meta.json").write_text(json.dumps({"embedder": embedder.name, "dim": int(vecs.shape[1]),
                                                     "chunks": len(chunks), "chunk_digest": digest}))
    cost = ""
    if embedder.tokens_used:
        cost = f", {embedder.tokens_used:,} tokens this run = ${embedder.tokens_used * 0.02 / 1e6:.3f}"
    print(f"embedded {len(chunks):,} chunks with {embedder.name} in {time.time() - t0:.0f}s{cost} -> {INDEX_DIR}")


if __name__ == "__main__":
    main()
