"""Dense retrieval, behind an interface with two implementations.

`sentence-transformers` is the default. The TF-IDF + truncated-SVD encoder is a
real fallback, not a stub: it is classical LSA, it runs anywhere numpy runs, and
it means the test suite and the whole evaluation pipeline execute on a machine
with no GPU and no 800 MB torch install.

Every run records which encoder produced it. A results table that does not say
which encoder it used is not a result.
"""

from __future__ import annotations

import numpy as np


class Encoder:
    name = "base"
    dim = 0

    def fit(self, texts: list[str]) -> "Encoder":
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        raise NotImplementedError

    @staticmethod
    def _l2(m: np.ndarray) -> np.ndarray:
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.clip(norms, 1e-9, None)


class SentenceTransformerEncoder(Encoder):
    """Default. bge-small-en-v1.5: 384 dims, 133 MB, and it was trained with an
    asymmetric query prefix, which we honour — skipping the prefix costs a
    couple of points of Recall@10 for no reason."""

    QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer
        self.model = SentenceTransformer(model_name)
        self.name = f"st:{model_name}"
        getter = getattr(self.model, "get_embedding_dimension", None) or \
            self.model.get_sentence_embedding_dimension
        self.dim = getter()

    def encode(self, texts: list[str]) -> np.ndarray:
        v = self.model.encode(texts, batch_size=32, show_progress_bar=False,
                              convert_to_numpy=True)
        return self._l2(np.asarray(v, dtype=np.float32))

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self.encode([self.QUERY_PREFIX + t for t in texts])


class TfidfSvdEncoder(Encoder):
    """Fallback. Fitted on the corpus, so it must be persisted with the index."""

    def __init__(self, dim: int = 256, min_df: int = 1):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        self.vec = TfidfVectorizer(sublinear_tf=True, min_df=min_df,
                                   ngram_range=(1, 2), max_features=60000,
                                   token_pattern=r"(?u)\b\w[\w.%\-]+\b")
        self.svd = TruncatedSVD(n_components=dim, random_state=0)
        self.dim = dim
        self.name = f"tfidf-svd:{dim}"
        self._fitted = False

    def fit(self, texts: list[str]) -> "TfidfSvdEncoder":
        X = self.vec.fit_transform(texts)
        self.svd.n_components = min(self.dim, max(2, min(X.shape) - 1))
        self.svd.fit(X)
        self.dim = self.svd.n_components
        self._fitted = True
        return self

    def encode(self, texts: list[str]) -> np.ndarray:
        if not self._fitted:
            raise RuntimeError("TfidfSvdEncoder.fit() must run before encode()")
        return self._l2(self.svd.transform(self.vec.transform(texts)).astype(np.float32))

    def encode_queries(self, texts: list[str]) -> np.ndarray:
        return self.encode(texts)


def build_encoder(spec: str) -> Encoder:
    """spec: 'st:<model>' | 'tfidf-svd:<dim>' | 'auto'"""
    if spec == "auto":
        try:
            return SentenceTransformerEncoder()
        except Exception:
            return TfidfSvdEncoder()
    if spec.startswith("st:"):
        return SentenceTransformerEncoder(spec[3:])
    if spec.startswith("tfidf-svd"):
        dim = int(spec.split(":")[1]) if ":" in spec else 256
        return TfidfSvdEncoder(dim)
    raise ValueError(f"unknown encoder spec: {spec}")


class DenseIndex:
    def __init__(self, encoder: Encoder):
        self.encoder = encoder
        self.ids: list[str] = []
        self.mat: np.ndarray | None = None

    def fit(self, ids: list[str], texts: list[str]) -> "DenseIndex":
        self.encoder.fit(texts)
        self.ids = list(ids)
        self.mat = self.encoder.encode(texts)
        return self

    def search(self, query: str, top_k: int = 20,
               allowed: set[int] | None = None) -> list[tuple[str, float]]:
        if self.mat is None:
            return []
        q = self.encoder.encode_queries([query])[0]
        sims = self.mat @ q                       # both sides L2-normalised
        if allowed is not None:
            mask = np.full(sims.shape, -np.inf, dtype=np.float32)
            idx = np.fromiter(allowed, dtype=int)
            if idx.size:
                mask[idx] = sims[idx]
            sims = mask
        k = min(top_k, len(self.ids))
        top = np.argpartition(-sims, k - 1)[:k] if k < len(sims) else np.arange(len(sims))
        top = top[np.argsort(-sims[top])]
        return [(self.ids[i], float(sims[i])) for i in top if np.isfinite(sims[i])]
