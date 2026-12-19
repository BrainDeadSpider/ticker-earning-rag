"""Core data model.

Everything that crosses a module boundary is one of these. Plain dataclasses on
purpose: the whole pipeline serialises to JSONL so that every intermediate stage
is inspectable with `jq` and diffable in git.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field, asdict
from typing import Any, Iterable


def _sid(*parts: Any) -> str:
    return hashlib.sha1("|".join(str(p) for p in parts).encode()).hexdigest()[:12]


# --------------------------------------------------------------------------- #
# Documents
# --------------------------------------------------------------------------- #

@dataclass
class DocMeta:
    """Everything we know about a source document before we open it."""
    doc_id: str
    company: str
    ticker: str
    doc_type: str            # earnings_call | annual_report_mdna | press_release
    fiscal_period: str       # "Q2 FY25"
    period_end: str          # ISO date, for recency filters
    source_url: str
    path: str
    currency: str = "INR"
    reporting_scale: str = "crore"   # the unit the company reports in
    pages: int = 0
    notes: str = ""


@dataclass
class Block:
    """One physically-extracted unit of a page: a paragraph or a table."""
    doc_id: str
    page: int
    order: int
    kind: str                # paragraph | table | heading
    text: str
    speaker: str | None = None
    role: str | None = None      # management | analyst | operator
    section: str | None = None   # "Prepared Remarks" | "Q&A" | MD&A heading

    @property
    def block_id(self) -> str:
        return f"{self.doc_id}:p{self.page}:b{self.order}"


@dataclass
class Chunk:
    """A retrievable unit. Carries enough metadata to build a citation."""
    chunk_id: str
    doc_id: str
    text: str
    page_start: int
    page_end: int
    section: str | None = None
    speaker: str | None = None
    role: str | None = None
    kind: str = "prose"          # prose | table | mixed
    n_tokens: int = 0
    company: str = ""
    ticker: str = ""
    fiscal_period: str = ""
    doc_type: str = ""
    reporting_scale: str = ""   # the unit the source reports in ("crore"), from the manifest

    @staticmethod
    def make_id(doc_id: str, idx: int) -> str:
        return f"{doc_id}#c{idx:04d}"

    def locator(self) -> str:
        pages = (f"p.{self.page_start}" if self.page_start == self.page_end
                 else f"pp.{self.page_start}-{self.page_end}")
        who = f", {self.speaker}" if self.speaker else ""
        return f"{self.company} {self.fiscal_period} {self.doc_type} ({pages}{who})"


# --------------------------------------------------------------------------- #
# Answers
# --------------------------------------------------------------------------- #

@dataclass
class Citation:
    chunk_id: str
    quote: str
    # filled by the verifier
    quote_status: str = "unchecked"   # exact | near | absent | unchecked
    quote_score: float = 0.0


@dataclass
class Claim:
    """One atomic assertion. The unit of verification and of redaction."""
    text: str
    citation: Citation
    # verification output
    numerals_total: int = 0
    numerals_quoted: int = 0
    numerals_derived: int = 0
    numerals_ungrounded: int = 0
    periods_unmatched: int = 0
    ungrounded_detail: list[dict] = field(default_factory=list)
    derivation_detail: list[dict] = field(default_factory=list)
    verdict: str = "unchecked"        # grounded | derived | ungrounded | uncited

    @property
    def is_clean(self) -> bool:
        return self.verdict in ("grounded", "derived")


@dataclass
class Answer:
    question: str
    status: str                       # answered | partial | refused | error
    claims: list[Claim] = field(default_factory=list)
    dropped_claims: list[Claim] = field(default_factory=list)
    refusal_reason: str | None = None
    retrieved: list[str] = field(default_factory=list)     # chunk_ids, ranked
    retriever: str = ""
    model: str = ""
    usage: dict = field(default_factory=dict)
    timings_ms: dict = field(default_factory=dict)
    gate_policy: str = ""
    notes: list[str] = field(default_factory=list)

    def to_text(self) -> str:
        """An error must never render as an empty string.

        It did, once: `status == "error"` fell through to joining an empty claim
        list, so a failed API call and a silent model looked identical in the
        evaluation output — and an empty answer reads to a human grader like a
        wrong answer. A pipeline failure is not a model failure and must not be
        scored as one."""
        if self.status == "error":
            return f"[SYSTEM ERROR - not a model answer] {self.refusal_reason or 'unknown'}"
        if self.status == "refused":
            return f"[no answer] {self.refusal_reason or 'Not supported by the corpus.'}"
        text = " ".join(c.text for c in self.claims).strip()
        return text or "[empty answer - no claims survived verification]"

    def to_json(self) -> str:
        return json.dumps(asdict(self), ensure_ascii=False, indent=2)


# --------------------------------------------------------------------------- #
# JSONL helpers
# --------------------------------------------------------------------------- #

def write_jsonl(path: str, rows: Iterable[Any]) -> int:
    """`default=str` because YAML silently promotes an unquoted 2025-03-31 to a
    `datetime.date`, which json cannot encode. Coercing at the manifest boundary
    (see cli.load_manifest) is the real fix; this is the backstop so one odd
    scalar can never destroy a completed ingest run."""
    n = 0
    with open(path, "w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(asdict(r) if hasattr(r, "__dataclass_fields__") else r,
                                ensure_ascii=False, default=str) + "\n")
            n += 1
    return n


def read_jsonl(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out
