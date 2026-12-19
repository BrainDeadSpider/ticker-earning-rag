"""The retrieval layer: three interchangeable retrievers behind one call.

Fusion is Reciprocal Rank Fusion rather than a weighted sum of scores, because
BM25 scores and cosine similarities live on incomparable scales. Normalising
them per query and mixing with a tuned weight works, and then quietly stops
working the moment the query mix changes — the weight was fitted to a
distribution, not to a truth. RRF only reads *ranks*, so it has one parameter
that barely matters and it cannot be overfitted to a 25-question eval set.

    RRF(d) = sum over retrievers r of  1 / (k + rank_r(d))

k=60 is the value from the original paper; the ablation in reports/ shows the
result is flat between 20 and 100, which is the point.
"""

from __future__ import annotations

import json
import os
import pickle
from dataclasses import dataclass

import numpy as np

from ..models import Chunk
from ..ingest.chunk import search_text
from .bm25 import BM25
from .dense import DenseIndex, build_encoder


@dataclass
class Hit:
    chunk_id: str
    score: float
    rank: int
    source: str = ""


class Retriever:
    """Holds the chunk store and both indexes; `search` picks the strategy."""

    def __init__(self, chunks: list[Chunk], encoder_spec: str = "auto"):
        self.chunks = chunks
        self.by_id = {c.chunk_id: c for c in chunks}
        self.ids = [c.chunk_id for c in chunks]
        self.pos = {cid: i for i, cid in enumerate(self.ids)}
        texts = [search_text(c) for c in chunks]
        self.bm25 = BM25().fit(self.ids, texts)
        self.dense = DenseIndex(build_encoder(encoder_spec)).fit(self.ids, texts)
        self.encoder_name = self.dense.encoder.name

    # ---------------- filters ---------------- #

    def _allowed(self, filters: dict | None) -> set[int] | None:
        if not filters:
            return None
        keep = set()
        for i, c in enumerate(self.chunks):
            ok = True
            for k, v in filters.items():
                got = getattr(c, k, None)
                if v is None or got is None:
                    continue
                vals = v if isinstance(v, (list, tuple, set)) else [v]
                if not any(str(x).lower() in str(got).lower() for x in vals):
                    ok = False
                    break
            if ok:
                keep.add(i)
        return keep

    # ---------------- search ---------------- #

    def search(self, query: str, top_k: int = 8, mode: str = "hybrid",
               pool: int = 30, rrf_k: int = 60,
               filters: dict | None = None) -> list[Hit]:
        allowed = self._allowed(filters)
        if mode == "bm25":
            raw = self.bm25.search(query, top_k, allowed)
            return [Hit(cid, s, i + 1, "bm25") for i, (cid, s) in enumerate(raw)]
        if mode == "dense":
            raw = self.dense.search(query, top_k, allowed)
            return [Hit(cid, s, i + 1, "dense") for i, (cid, s) in enumerate(raw)]
        if mode != "hybrid":
            raise ValueError(f"unknown retrieval mode: {mode}")

        lex = self.bm25.search(query, pool, allowed)
        vec = self.dense.search(query, pool, allowed)
        fused: dict[str, float] = {}
        origin: dict[str, set[str]] = {}
        for name, runs in (("bm25", lex), ("dense", vec)):
            for rank, (cid, _) in enumerate(runs, start=1):
                fused[cid] = fused.get(cid, 0.0) + 1.0 / (rrf_k + rank)
                origin.setdefault(cid, set()).add(name)
        ranked = sorted(fused.items(), key=lambda kv: -kv[1])[:top_k]
        return [Hit(cid, s, i + 1, "+".join(sorted(origin[cid])))
                for i, (cid, s) in enumerate(ranked)]

    def get(self, chunk_id: str) -> Chunk | None:
        return self.by_id.get(chunk_id)

    # ---------------- persistence ---------------- #

    def save(self, path: str) -> None:
        os.makedirs(path, exist_ok=True)
        with open(os.path.join(path, "bm25.json"), "w") as fh:
            json.dump(self.bm25.to_dict(), fh)
        np.savez_compressed(os.path.join(path, "dense.npz"),
                            mat=self.dense.mat, ids=np.array(self.ids))
        with open(os.path.join(path, "encoder.pkl"), "wb") as fh:
            pickle.dump(self.dense.encoder, fh)
        with open(os.path.join(path, "meta.json"), "w") as fh:
            json.dump({"encoder": self.encoder_name, "n_chunks": len(self.chunks)}, fh)

    @classmethod
    def load(cls, path: str, chunks: list[Chunk]) -> "Retriever":
        obj = cls.__new__(cls)
        obj.chunks = chunks
        obj.by_id = {c.chunk_id: c for c in chunks}
        obj.ids = [c.chunk_id for c in chunks]
        obj.pos = {cid: i for i, cid in enumerate(obj.ids)}
        with open(os.path.join(path, "bm25.json")) as fh:
            obj.bm25 = BM25.from_dict(json.load(fh))
        with open(os.path.join(path, "encoder.pkl"), "rb") as fh:
            enc = pickle.load(fh)
        obj.dense = DenseIndex(enc)
        z = np.load(os.path.join(path, "dense.npz"), allow_pickle=True)
        obj.dense.mat = z["mat"]
        obj.dense.ids = [str(x) for x in z["ids"]]
        obj.encoder_name = enc.name
        return obj
