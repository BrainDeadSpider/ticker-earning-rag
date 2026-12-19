"""Deterministic Financial Knowledge Graph (NetworkX + SQLite) over TICKER chunks.

Why add a Knowledge Graph alongside BM25 + Dense Vector Retrieval?
-----------------------------------------------------------------
Vector search finds semantically similar prose, and BM25 finds exact lexical
tokens, but neither explicitly links structured `(Company, Metric, Period) -> Value`
facts across documents. For comparative or multi-period questions ("Compare
Eternal's FY25 vs FY26 delivery charges" or "Which executives spoke on Kotak Q4
vs Reliance Q4?"), a lightweight property graph provides:

1. Exact entity/period/metric lookup with page-level provenance (`chunk_id`, `page`).
2. Cross-period and cross-company multi-hop traversal in microseconds.
3. Zero LLM-extraction hallucination risk: facts are parsed deterministically
   from TICKER's period-keyed table lines (`Metric - FY26 = 9,065; FY25 = 5,728`)
   and verified chunk metadata (`company`, `ticker`, `fiscal_period`, `speaker`).
"""

from __future__ import annotations

import json
import re
import sqlite3
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Iterable

import networkx as nx


# Matches TICKER's period-keyed table lines emitted by `ingest/tables.py`:
#   "Delivery and related charges - FY26 = 9,065; INR crore FY25 = 5,728"
#   "Book Value Per Share (₹)* - US$ = 7.0; FY 2025-26 = 668.0; FY 2024-25 = 623.1"
_KEYED_LINE_RE = re.compile(r"^(?P<metric>[^=\n]{3,110}?)\s+-\s+(?P<rest>.+=.+)$")
_PAIR_RE = re.compile(
    r"(?P<period>(?:FY\s*\d{2,4}(?:-\d{2,4})?|Q[1-4]\s*FY\s*\d{2,4}|H[12]\s*FY\s*\d{2,4}|9M\s*FY\s*\d{2,4}|US\$|INR[^=]{0,20}|YoY[^=]{0,15}|QoQ[^=]{0,15}))"
    r"\s*=\s*(?P<value>[-+(₹$€£\d.,%]+(?:\s*(?:%|bps|crore|cr|lakh|mn|bn|million|billion))?)",
    re.IGNORECASE,
)

# Common company aliases for fast entity resolution from natural-language questions
COMPANY_ALIASES: dict[str, list[str]] = {
    "Asian Paints": ["asian paints", "asianpaint", "apnt"],
    "Eternal Limited": ["eternal", "zomato", "blinkit", "hyperpure", "district"],
    "Infosys Limited": ["infosys", "infy"],
    "Kotak Mahindra Bank": ["kotak", "kotak mahindra", "kmb", "kotakbank"],
    "Reliance Industries": ["reliance", "ril", "jio", "o2c", "reliance retail"],
    "Tata Consultancy Services": ["tcs", "tata consultancy"],
}


@dataclass(frozen=True)
class KGFact:
    company: str
    ticker: str
    metric: str
    period: str
    value: str
    unit: str
    doc_id: str
    chunk_id: str
    page: int
    quote: str

    def to_context_line(self) -> str:
        unit_str = f" ({self.unit})" if self.unit else ""
        return (
            f"[KG FACT | {self.chunk_id} | {self.doc_id} p.{self.page}] "
            f"{self.company} | {self.metric} | {self.period} = {self.value}{unit_str}"
        )


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip())


def _canonical_period(raw: str) -> str:
    s = _norm(raw)
    s = re.sub(r"(?i)^inr\s*(?:crore|cr|mn|bn)?\s*", "", s).strip()
    return s


def _tokenize(s: str) -> set[str]:
    return {t for t in re.findall(r"[a-z0-9]+", s.lower()) if len(t) > 1}


def extract_facts_from_chunk(chunk: dict) -> list[KGFact]:
    """Deterministically extract `(Company, Metric, Period, Value)` facts from a chunk."""
    text = chunk.get("text") or ""
    company = chunk.get("company") or chunk.get("doc_id") or "Unknown"
    ticker = chunk.get("ticker") or ""
    unit = chunk.get("reporting_scale") or ""
    doc_id = chunk.get("doc_id") or ""
    chunk_id = chunk.get("chunk_id") or ""
    page = int(chunk.get("page_start") or 0)

    facts: list[KGFact] = []
    for raw_line in text.splitlines():
        line = _norm(raw_line)
        if " = " not in line or " - " not in line:
            continue
        m = _KEYED_LINE_RE.match(line)
        if not m:
            continue
        metric = _norm(m.group("metric"))
        # Skip overly noisy / header lines
        if len(metric) < 3 or metric.lower().startswith(("particulars", "note", "table")):
            continue
        rest = m.group("rest")
        for seg in rest.split(";"):
            seg = _norm(seg)
            if "=" not in seg:
                continue
            pm = _PAIR_RE.search(seg)
            if not pm:
                # Fallback: clean `Period = Number`
                left, right = seg.split("=", 1)
                period = _canonical_period(left)
                val = _norm(right)
                if not period or len(period) > 35 or not re.search(r"\d", val):
                    continue
            else:
                period = _canonical_period(pm.group("period"))
                val = _norm(pm.group("value"))
            if not period or not val or len(val) > 40:
                continue
            facts.append(
                KGFact(
                    company=company,
                    ticker=ticker,
                    metric=metric,
                    period=period,
                    value=val,
                    unit=unit,
                    doc_id=doc_id,
                    chunk_id=chunk_id,
                    page=page,
                    quote=line[:220],
                )
            )
    return facts


class FinancialKnowledgeGraph:
    """In-memory NetworkX MultiDiGraph backed by SQLite for persistence."""

    def __init__(self) -> None:
        self.g = nx.MultiDiGraph()
        self.facts: list[KGFact] = []
        self.companies: set[str] = set()
        self.speakers: dict[str, set[tuple[str, str]]] = {}  # company -> {(speaker, doc_id)}

    @classmethod
    def build_from_chunks(cls, chunks: Iterable[dict]) -> "FinancialKnowledgeGraph":
        kg = cls()
        seen_facts: set[tuple] = set()

        for ch in chunks:
            company = ch.get("company") or ch.get("doc_id") or "Unknown"
            ticker = ch.get("ticker") or ""
            doc_id = ch.get("doc_id") or ""
            period = ch.get("fiscal_period") or ""
            speaker = ch.get("speaker")
            role = ch.get("role") or ""

            kg.companies.add(company)
            c_node = f"company:{company}"
            d_node = f"doc:{doc_id}"
            kg.g.add_node(c_node, kind="Company", name=company, ticker=ticker)
            kg.g.add_node(d_node, kind="Document", doc_id=doc_id, fiscal_period=period,
                          doc_type=ch.get("doc_type", ""))
            if not kg.g.has_edge(c_node, d_node):
                kg.g.add_edge(c_node, d_node, relation="FILED")

            if speaker:
                s_node = f"speaker:{speaker}"
                kg.g.add_node(s_node, kind="Speaker", name=speaker, role=role)
                if not kg.g.has_edge(s_node, d_node):
                    kg.g.add_edge(s_node, d_node, relation="SPOKE_IN", company=company)
                kg.speakers.setdefault(company, set()).add((speaker, doc_id))

            for fact in extract_facts_from_chunk(ch):
                dedup_key = (fact.company, fact.metric.lower(), fact.period.lower(), fact.value, fact.chunk_id)
                if dedup_key in seen_facts:
                    continue
                seen_facts.add(dedup_key)
                kg.facts.append(fact)

                m_node = f"metric:{fact.metric.lower()}"
                p_node = f"period:{fact.period.upper()}"
                kg.g.add_node(m_node, kind="Metric", name=fact.metric)
                kg.g.add_node(p_node, kind="Period", name=fact.period)
                kg.g.add_edge(
                    c_node,
                    m_node,
                    relation="REPORTED",
                    period=fact.period,
                    value=fact.value,
                    unit=fact.unit,
                    doc_id=fact.doc_id,
                    chunk_id=fact.chunk_id,
                    page=fact.page,
                    quote=fact.quote,
                )
                if not kg.g.has_edge(m_node, p_node):
                    kg.g.add_edge(m_node, p_node, relation="MEASURED_IN")

        return kg

    @classmethod
    def build_from_jsonl(cls, chunks_jsonl: str | Path) -> "FinancialKnowledgeGraph":
        with open(chunks_jsonl, encoding="utf-8") as fh:
            chunks = [json.loads(line) for line in fh if line.strip()]
        return cls.build_from_chunks(chunks)

    # ---------------- persistence ---------------- #

    def save_sqlite(self, db_path: str | Path) -> Path:
        p = Path(db_path)
        p.parent.mkdir(parents=True, exist_ok=True)
        conn = sqlite3.connect(str(p))
        try:
            conn.executescript(
                """
                DROP TABLE IF EXISTS kg_nodes;
                DROP TABLE IF EXISTS kg_edges;
                DROP TABLE IF EXISTS kg_facts;
                CREATE TABLE kg_nodes (
                    node_id TEXT PRIMARY KEY,
                    kind TEXT NOT NULL,
                    attrs_json TEXT NOT NULL
                );
                CREATE TABLE kg_edges (
                    src TEXT NOT NULL,
                    dst TEXT NOT NULL,
                    relation TEXT NOT NULL,
                    attrs_json TEXT NOT NULL
                );
                CREATE TABLE kg_facts (
                    company TEXT NOT NULL,
                    ticker TEXT,
                    metric TEXT NOT NULL,
                    period TEXT NOT NULL,
                    value TEXT NOT NULL,
                    unit TEXT,
                    doc_id TEXT NOT NULL,
                    chunk_id TEXT NOT NULL,
                    page INTEGER NOT NULL,
                    quote TEXT NOT NULL
                );
                CREATE INDEX idx_kg_facts_company ON kg_facts(company);
                CREATE INDEX idx_kg_facts_metric ON kg_facts(metric);
                CREATE INDEX idx_kg_edges_src ON kg_edges(src);
                """
            )
            conn.executemany(
                "INSERT INTO kg_nodes VALUES (?, ?, ?)",
                [(nid, data.get("kind", ""), json.dumps(data)) for nid, data in self.g.nodes(data=True)],
            )
            conn.executemany(
                "INSERT INTO kg_edges VALUES (?, ?, ?, ?)",
                [(u, v, data.get("relation", ""), json.dumps(data)) for u, v, data in self.g.edges(data=True)],
            )
            conn.executemany(
                "INSERT INTO kg_facts VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                [
                    (f.company, f.ticker, f.metric, f.period, f.value, f.unit,
                     f.doc_id, f.chunk_id, f.page, f.quote)
                    for f in self.facts
                ],
            )
            conn.commit()
        finally:
            conn.close()
        return p

    # ---------------- querying ---------------- #

    def resolve_companies(self, question: str) -> list[str]:
        q = question.lower()
        found: list[str] = []
        for comp in sorted(self.companies):
            aliases = COMPANY_ALIASES.get(comp, [comp.lower()])
            if comp.lower() in q or any(re.search(rf"\b{re.escape(a)}\b", q) for a in aliases):
                found.append(comp)
        return found

    def query_facts(self, question: str, *, companies: list[str] | None = None,
                    top_k: int = 8) -> list[KGFact]:
        """Rank KG facts by company match + metric/period lexical overlap."""
        target_companies = set(companies if companies is not None else self.resolve_companies(question))
        q_tokens = _tokenize(question)
        scored: list[tuple[float, KGFact]] = []

        for f in self.facts:
            if target_companies and f.company not in target_companies:
                continue
            m_tokens = _tokenize(f.metric)
            p_tokens = _tokenize(f.period)
            m_overlap = len(q_tokens & m_tokens)
            p_overlap = len(q_tokens & p_tokens)
            if m_overlap == 0 and not target_companies:
                continue
            # Prefer strong metric token precision + period alignment
            score = (
                2.5 * (m_overlap / max(1, len(m_tokens) ** 0.5))
                + 1.0 * p_overlap
                + (1.5 if f.company in target_companies else 0.0)
            )
            if m_overlap > 0:
                scored.append((score, f))

        scored.sort(key=lambda x: (-x[0], x[1].company, x[1].metric, x[1].period))
        return [f for _, f in scored[:top_k]]

    def multi_hop_compare(self, company: str, metric_keyword: str) -> list[KGFact]:
        """Traverse `(Company) -[REPORTED]-> (Metric)` across all periods."""
        c_node = f"company:{company}"
        if c_node not in self.g:
            return []
        kw = metric_keyword.lower()
        out: list[KGFact] = []
        for _, m_node, data in self.g.out_edges(c_node, data=True):
            if data.get("relation") != "REPORTED":
                continue
            metric_name = self.g.nodes[m_node].get("name", "")
            if kw in metric_name.lower():
                out.append(
                    KGFact(
                        company=company,
                        ticker=self.g.nodes[c_node].get("ticker", ""),
                        metric=metric_name,
                        period=data["period"],
                        value=data["value"],
                        unit=data["unit"],
                        doc_id=data["doc_id"],
                        chunk_id=data["chunk_id"],
                        page=data["page"],
                        quote=data["quote"],
                    )
                )
        return out

    def stats(self) -> dict:
        kind_counts: dict[str, int] = {}
        for _, d in self.g.nodes(data=True):
            k = d.get("kind", "Other")
            kind_counts[k] = kind_counts.get(k, 0) + 1
        return {
            "nodes": self.g.number_of_nodes(),
            "edges": self.g.number_of_edges(),
            "facts": len(self.facts),
            "companies": len(self.companies),
            "node_kinds": kind_counts,
        }


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    chunks_p = root / "data" / "processed" / "chunks.jsonl"
    db_p = root / "data" / "index" / "kg.sqlite"
    kg = FinancialKnowledgeGraph.build_from_jsonl(chunks_p)
    kg.save_sqlite(db_p)
    print("Built FinancialKnowledgeGraph:", json.dumps(kg.stats(), indent=2))
    print("Saved SQLite KG to:", db_p)


if __name__ == "__main__":
    main()
