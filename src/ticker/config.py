"""Configuration. Every knob that could change a reported number lives here and
gets stamped into the run manifest, so a result in the README can be traced back
to the settings that produced it."""

from __future__ import annotations

import os
from dataclasses import dataclass, field, asdict

import yaml

DEFAULTS: dict = {
    "paths": {
        "raw": "data/raw",
        "manifest": "data/manifest.yaml",
        "processed": "data/processed",
        "index": "data/index",
        "reports": "reports",
        "cache": ".cache/llm",
        "evalset": "evalset",
    },
    "chunking": {"target_tokens": 420, "max_tokens": 700, "overlap_tokens": 60},
    "retrieval": {"mode": "hybrid", "top_k": 8, "pool": 30, "rrf_k": 60,
                  "encoder": "auto"},
    "generation": {"provider": "anthropic", "model": "claude-haiku-4-5-20251001",
                   "max_tokens": 3000, "temperature": 0.0},
    "judge": {"provider": "", "model": "claude-sonnet-5",
              "max_tokens": 1500, "temperature": 0.0},
    "verification": {"rel_tol": 1e-6, "trailing_zero_rounding": True,
                     "gate_policy": "redact", "min_quote_words": 4},
    "prices": {                       # USD per million tokens (input, output)
        "claude-haiku-4-5-20251001": [1.00, 5.00],
        "claude-sonnet-5": [2.00, 10.00],
        "claude-opus-5": [5.00, 25.00],
        "gpt-5.6-luna": [0.20, 1.20],
        "gpt-5.6-terra": [2.00, 12.00],
        "gpt-5.6-sol": [5.00, 30.00],
    },
    "seed": 7,
}


def _merge(base: dict, over: dict) -> dict:
    out = dict(base)
    for k, v in (over or {}).items():
        out[k] = _merge(base[k], v) if isinstance(v, dict) and isinstance(base.get(k), dict) else v
    return out


@dataclass
class Config:
    data: dict = field(default_factory=lambda: dict(DEFAULTS))

    @classmethod
    def load(cls, path: str | None = "config.yaml") -> "Config":
        if path and os.path.exists(path):
            with open(path) as fh:
                return cls(_merge(DEFAULTS, yaml.safe_load(fh) or {}))
        return cls(dict(DEFAULTS))

    def __getitem__(self, key: str):
        return self.data[key]

    def get(self, dotted: str, default=None):
        node = self.data
        for part in dotted.split("."):
            if not isinstance(node, dict) or part not in node:
                return default
            node = node[part]
        return node

    def as_dict(self) -> dict:
        return self.data
