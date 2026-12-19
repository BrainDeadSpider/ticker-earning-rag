"""BM25, written out rather than imported.

Two reasons, one honest and one practical.

Honest: this is the retrieval baseline every dense method in this repo has to
beat, and quoting a lift over a baseline you cannot explain is the exact failure
mode this project is built to avoid. k1 and b are three lines of code; if they
are going to appear in a results table they should be three lines I can walk
someone through.

Practical: the tokenizer is the part that actually matters here, and no
off-the-shelf one does the right thing with financial text. `1,23,456` and
`123456` must collide. `23.6%` must yield `23.6` *and* `236` basis-point-free
forms. Ticker symbols and fiscal periods must survive. Exact figures and rare
jargon are precisely where lexical retrieval beats embeddings, so throwing that
away in tokenisation gives up the one advantage BM25 has.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict

STOPWORDS = {
    "a", "an", "the", "and", "or", "of", "to", "in", "on", "for", "is", "are",
    "was", "were", "be", "been", "it", "its", "this", "that", "these", "those",
    "we", "our", "you", "your", "i", "as", "at", "by", "with", "from", "so",
    "if", "then", "than", "but", "not", "have", "has", "had", "do", "does",
    "did", "will", "would", "can", "could", "should", "there", "their", "they",
}

WORD_RE = re.compile(r"[a-z][a-z'\-]*")
NUM_RE = re.compile(r"\d[\d,]*\.?\d*%?")


def tokenize(text: str) -> list[str]:
    low = text.lower()
    toks: list[str] = []

    for m in NUM_RE.finditer(low):
        raw = m.group(0)
        bare = raw.rstrip("%").replace(",", "")
        if not bare or bare == ".":
            continue
        toks.append(bare)                        # 1,23,456 -> 123456
        if raw.endswith("%"):
            toks.append(bare + "%")
        if "." in bare:                          # 23.60 -> also 23.6
            trimmed = bare.rstrip("0").rstrip(".")
            if trimmed and trimmed != bare:
                toks.append(trimmed)

    for m in WORD_RE.finditer(low):
        w = m.group(0)
        if len(w) < 2 or w in STOPWORDS:
            continue
        toks.append(w)
        if len(w) > 4 and w.endswith("s") and not w.endswith("ss"):
            toks.append(w[:-1])                  # margins -> margin
    return toks


class BM25:
    """Okapi BM25. k1 controls term-frequency saturation, b controls how hard
    long documents are penalised. b is lowered from the usual 0.75 because our
    chunks are already length-normalised by the chunker — penalising length
    twice pushes retrieval toward table fragments."""

    def __init__(self, k1: float = 1.4, b: float = 0.6):
        self.k1, self.b = k1, b
        self.ids: list[str] = []
        self.doc_len: list[int] = []
        self.avgdl: float = 0.0
        self.postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        self.df: Counter = Counter()
        self.N = 0

    def fit(self, ids: list[str], texts: list[str]) -> "BM25":
        self.ids = list(ids)
        self.N = len(ids)
        for i, text in enumerate(texts):
            tf = Counter(tokenize(text))
            self.doc_len.append(sum(tf.values()))
            for term, f in tf.items():
                self.postings[term].append((i, f))
                self.df[term] += 1
        self.avgdl = (sum(self.doc_len) / self.N) if self.N else 0.0
        return self

    def idf(self, term: str) -> float:
        df = self.df.get(term, 0)
        if df == 0:
            return 0.0
        return math.log(1.0 + (self.N - df + 0.5) / (df + 0.5))

    def search(self, query: str, top_k: int = 20,
               allowed: set[int] | None = None) -> list[tuple[str, float]]:
        scores: dict[int, float] = defaultdict(float)
        for term in set(tokenize(query)):
            idf = self.idf(term)
            if idf == 0.0:
                continue
            for i, f in self.postings[term]:
                if allowed is not None and i not in allowed:
                    continue
                norm = 1.0 - self.b + self.b * (self.doc_len[i] / (self.avgdl or 1.0))
                scores[i] += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * norm)
        ranked = sorted(scores.items(), key=lambda kv: -kv[1])[:top_k]
        return [(self.ids[i], s) for i, s in ranked]

    def to_dict(self) -> dict:
        return {"k1": self.k1, "b": self.b, "ids": self.ids,
                "doc_len": self.doc_len, "avgdl": self.avgdl, "N": self.N,
                "postings": {t: p for t, p in self.postings.items()},
                "df": dict(self.df)}

    @classmethod
    def from_dict(cls, d: dict) -> "BM25":
        o = cls(d["k1"], d["b"])
        o.ids, o.doc_len, o.avgdl, o.N = d["ids"], d["doc_len"], d["avgdl"], d["N"]
        o.postings = defaultdict(list, {t: [tuple(x) for x in p]
                                        for t, p in d["postings"].items()})
        o.df = Counter(d["df"])
        return o
