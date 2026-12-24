"""Statistics a PM needs to not fool themselves.

  percentile()   p50 / p95 / p99. Linear interpolation, like numpy's default.
  min_n_for()    how many samples before a percentile means anything. p99 from 40
                 requests is the 40th-slowest request... i.e. it's just the max.
  wilson()       95% confidence interval for a pass rate. "82% correct" on 60 cases is
                 really "somewhere between ~70% and ~90%".
  paired_bootstrap()  is version B actually better than A on the SAME cases, or is the
                 difference inside the noise?
"""
from __future__ import annotations

import math
import random


def percentile(xs, q: float):
    xs = sorted(x for x in xs if x is not None)
    if not xs:
        return None
    if len(xs) == 1:
        return xs[0]
    pos = (len(xs) - 1) * q / 100
    lo, hi = math.floor(pos), math.ceil(pos)
    return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)


def min_n_for(q: float) -> int:
    """Rule of thumb: you want >= ~10 samples beyond the percentile for it to be stable."""
    return math.ceil(10 / (1 - q / 100))  # p50 -> 20, p95 -> 200, p99 -> 1000


def latency_summary(xs) -> dict:
    xs = [x for x in xs if x is not None]
    out = {"n": len(xs)}
    for q in (50, 90, 95, 99):
        out[f"p{q}"] = percentile(xs, q)
        out[f"p{q}_reliable"] = len(xs) >= min_n_for(q)
    out["mean"] = sum(xs) / len(xs) if xs else None
    out["max"] = max(xs) if xs else None
    return out


def wilson(k: int, n: int, z: float = 1.96):
    if n == 0:
        return (None, None, None)
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (p, max(0.0, c - h), min(1.0, c + h))


def paired_bootstrap(a: list[float], b: list[float], iters: int = 5000, seed: int = 0):
    """Mean of (b - a) over paired cases, with a 95% bootstrap CI."""
    assert len(a) == len(b) and a
    d = [y - x for x, y in zip(a, b)]
    rng = random.Random(seed)
    n = len(d)
    means = sorted(sum(d[rng.randrange(n)] for _ in range(n)) / n for _ in range(iters))
    return sum(d) / n, means[int(0.025 * iters)], means[int(0.975 * iters)]


def cohen_kappa(x: list[bool], y: list[bool]) -> float | None:
    n = len(x)
    if n == 0:
        return None
    po = sum(a == b for a, b in zip(x, y)) / n
    px, py = sum(x) / n, sum(y) / n
    pe = px * py + (1 - px) * (1 - py)
    return None if pe == 1 else (po - pe) / (1 - pe)
