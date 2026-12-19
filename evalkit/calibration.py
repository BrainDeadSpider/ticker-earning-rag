"""Judge calibration.

An LLM-as-judge score is not a measurement until you know how often the judge
agrees with a human. Quoting a judge score without an agreement number is
quoting the opinion of an unvalidated instrument.

Two things this module insists on that most calibration code skips:

**Chance-corrected agreement.** With four labels and a skewed distribution, raw
agreement flatters badly — a judge that answers CORRECT every time scores 70%
against a suite that is 70% correct. Cohen's kappa removes that floor, and it is
the number that goes on the CV, with raw agreement alongside for readability.

**A held-out split.** The rubric gets iterated against human grades; that is
normal and fine. But agreement measured on the items you tuned against is a
training score, and reporting it as a validation score is the same error as
quoting in-sample R². The rubric is tuned on `dev`, and the number that gets
reported is measured on `holdout`, which the rubric never saw.
"""

from __future__ import annotations

import random
from collections import Counter
from dataclasses import dataclass, field

from .metrics import bootstrap_ci


@dataclass
class Agreement:
    n: int
    raw: float
    kappa: float
    raw_ci: tuple[float, float] = (0.0, 0.0)
    kappa_ci: tuple[float, float] = (0.0, 0.0)
    labels: list[str] = field(default_factory=list)
    matrix: dict[str, dict[str, int]] = field(default_factory=dict)
    per_label: dict[str, dict[str, float]] = field(default_factory=dict)
    split: str = "all"

    def as_dict(self) -> dict:
        return {"split": self.split, "n": self.n, "raw_agreement": self.raw,
                "cohens_kappa": self.kappa, "raw_ci": list(self.raw_ci),
                "kappa_ci": list(self.kappa_ci), "labels": self.labels,
                "confusion": self.matrix, "per_label": self.per_label}


def cohens_kappa(a: list[str], b: list[str]) -> float:
    n = len(a)
    if n == 0:
        return float("nan")
    po = sum(1 for x, y in zip(a, b) if x == y) / n
    ca, cb = Counter(a), Counter(b)
    labels = set(a) | set(b)
    pe = sum((ca[l] / n) * (cb[l] / n) for l in labels)
    if abs(1.0 - pe) < 1e-12:
        return 1.0 if po == 1.0 else 0.0
    return (po - pe) / (1.0 - pe)


def agreement(human: dict[str, str], judge: dict[str, str],
              split: str = "all", seed: int = 7) -> Agreement:
    ids = sorted(set(human) & set(judge))
    h = [human[i] for i in ids]
    j = [judge[i] for i in ids]
    n = len(ids)
    if n == 0:
        return Agreement(0, float("nan"), float("nan"), split=split)

    raw = sum(1 for x, y in zip(h, j) if x == y) / n
    kap = cohens_kappa(h, j)

    labels = sorted(set(h) | set(j))
    matrix = {hl: {jl: 0 for jl in labels} for hl in labels}
    for x, y in zip(h, j):
        matrix[x][y] += 1

    per_label: dict[str, dict[str, float]] = {}
    for l in labels:
        tp = sum(1 for x, y in zip(h, j) if x == l and y == l)
        fp = sum(1 for x, y in zip(h, j) if x != l and y == l)
        fn = sum(1 for x, y in zip(h, j) if x == l and y != l)
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        per_label[l] = {"support": sum(1 for x in h if x == l),
                        "judge_precision": round(p, 3),
                        "judge_recall": round(r, 3),
                        "f1": round(2 * p * r / (p + r), 3) if p + r else 0.0}

    hits = [1.0 if x == y else 0.0 for x, y in zip(h, j)]
    _, rlo, rhi = bootstrap_ci(hits, seed=seed)

    rng = random.Random(seed)
    draws = []
    for _ in range(1000):
        idx = [rng.randrange(n) for _ in range(n)]
        draws.append(cohens_kappa([h[i] for i in idx], [j[i] for i in idx]))
    draws = sorted(d for d in draws if d == d)
    klo = draws[int(0.025 * len(draws))] if draws else float("nan")
    khi = draws[int(0.975 * len(draws))] if draws else float("nan")

    return Agreement(n=n, raw=round(raw, 4), kappa=round(kap, 4),
                     raw_ci=(rlo, rhi), kappa_ci=(round(klo, 4), round(khi, 4)),
                     labels=labels, matrix=matrix, per_label=per_label, split=split)


def split_items(ids: list[str], dev_frac: float = 0.5, seed: int = 7
                ) -> tuple[list[str], list[str]]:
    """Deterministic dev/holdout split. Seeded and sorted so the split is
    reproducible across machines — an unseeded split silently reshuffles which
    items your reported number was measured on."""
    ids = sorted(ids)
    rng = random.Random(seed)
    shuffled = ids[:]
    rng.shuffle(shuffled)
    cut = int(round(len(shuffled) * dev_frac))
    return sorted(shuffled[:cut]), sorted(shuffled[cut:])


def interpret_kappa(k: float) -> str:
    """Landis & Koch bands. Included so the README states the reading rather
    than leaving a bare 0.61 to be interpreted generously."""
    if k != k:
        return "undefined"
    for lo, name in ((0.81, "almost perfect"), (0.61, "substantial"),
                     (0.41, "moderate"), (0.21, "fair"), (0.0, "slight")):
        if k >= lo:
            return name
    return "poor (worse than chance)"
