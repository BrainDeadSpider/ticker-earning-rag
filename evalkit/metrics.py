"""Metrics, with intervals attached.

Every number this harness reports comes from a small sample — 25 questions, not
25,000 — and a point estimate off 25 items invites exactly the wrong reading.
So `bootstrap_ci` is not an optional extra here: any headline metric that gets
printed gets printed with its interval, and the interval is usually wide enough
to stop a comparison from being over-claimed. That is the intended effect.
"""

from __future__ import annotations

import math
import random
from typing import Callable, Sequence


# --------------------------------------------------------------------------- #
# Retrieval
# --------------------------------------------------------------------------- #

def recall_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if not relevant:
        return float("nan")
    return len(set(ranked[:k]) & relevant) / len(relevant)


def precision_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    if k == 0:
        return 0.0
    return len(set(ranked[:k]) & relevant) / k


def hit_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    return 1.0 if set(ranked[:k]) & relevant else 0.0


def mrr(ranked: Sequence[str], relevant: set[str]) -> float:
    for i, r in enumerate(ranked, start=1):
        if r in relevant:
            return 1.0 / i
    return 0.0


def ndcg_at_k(ranked: Sequence[str], relevant: set[str], k: int) -> float:
    """Binary gains. Log discount from rank 1, so rank 1 is worth 1.0."""
    dcg = sum(1.0 / math.log2(i + 1)
              for i, r in enumerate(ranked[:k], start=1) if r in relevant)
    ideal = sum(1.0 / math.log2(i + 1)
                for i in range(1, min(len(relevant), k) + 1))
    return dcg / ideal if ideal else float("nan")


# --------------------------------------------------------------------------- #
# Classification (refusal behaviour)
# --------------------------------------------------------------------------- #

def confusion(y_true: Sequence[bool], y_pred: Sequence[bool]) -> dict[str, int]:
    tp = sum(1 for t, p in zip(y_true, y_pred) if t and p)
    fp = sum(1 for t, p in zip(y_true, y_pred) if not t and p)
    fn = sum(1 for t, p in zip(y_true, y_pred) if t and not p)
    tn = sum(1 for t, p in zip(y_true, y_pred) if not t and not p)
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def prf(y_true: Sequence[bool], y_pred: Sequence[bool]) -> dict[str, float]:
    c = confusion(y_true, y_pred)
    p = c["tp"] / (c["tp"] + c["fp"]) if (c["tp"] + c["fp"]) else 0.0
    r = c["tp"] / (c["tp"] + c["fn"]) if (c["tp"] + c["fn"]) else 0.0
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return {"precision": round(p, 4), "recall": round(r, 4), "f1": round(f1, 4), **c}


# --------------------------------------------------------------------------- #
# Uncertainty
# --------------------------------------------------------------------------- #

def bootstrap_ci(values: Sequence[float], stat: Callable[[Sequence[float]], float] = None,
                 n: int = 2000, alpha: float = 0.05,
                 seed: int = 7) -> tuple[float, float, float]:
    """Percentile bootstrap over items. Returns (point, low, high)."""
    vals = [v for v in values if v == v]          # drop NaN
    if not vals:
        return float("nan"), float("nan"), float("nan")
    stat = stat or (lambda xs: sum(xs) / len(xs))
    point = stat(vals)
    rng = random.Random(seed)
    m = len(vals)
    draws = []
    for _ in range(n):
        sample = [vals[rng.randrange(m)] for _ in range(m)]
        draws.append(stat(sample))
    draws.sort()
    lo = draws[int(alpha / 2 * n)]
    hi = draws[min(n - 1, int((1 - alpha / 2) * n))]
    return round(point, 4), round(lo, 4), round(hi, 4)


def paired_bootstrap(a: Sequence[float], b: Sequence[float], n: int = 2000,
                     seed: int = 7) -> dict:
    """Is system A better than system B on the *same* items?

    Paired, because unpaired intervals on 25 items overlap for almost any real
    difference and would make every comparison in this repo look inconclusive
    when several of them are not. Returns the mean difference, its interval, and
    the fraction of resamples where A wins — reported instead of a p-value, which
    would imply more testing rigour than 25 items can support.
    """
    pairs = [(x, y) for x, y in zip(a, b) if x == x and y == y]
    if not pairs:
        return {"delta": float("nan")}
    rng = random.Random(seed)
    m = len(pairs)
    base = sum(x - y for x, y in pairs) / m
    diffs = []
    for _ in range(n):
        s = [pairs[rng.randrange(m)] for _ in range(m)]
        diffs.append(sum(x - y for x, y in s) / m)
    diffs.sort()
    return {
        "delta": round(base, 4),
        "ci_low": round(diffs[int(0.025 * n)], 4),
        "ci_high": round(diffs[min(n - 1, int(0.975 * n))], 4),
        "p_a_better": round(sum(1 for d in diffs if d > 0) / n, 3),
        "n_pairs": m,
    }
