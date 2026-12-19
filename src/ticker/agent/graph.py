"""Stateful LangGraph Verification-Gated Financial Analyst Agent for TICKER.

Architecture (mirrors enterprise Agentic Journeys + Agent Bench + AI Shield):

    plan_and_route
          │
          ▼
    retrieve_hybrid_and_kg  ◄───────────────┐
          │                                 │
          ▼                                 │ (ungrounded > 0 & retries < max_retries)
    generate_claims                         │
          │                                 │
          ▼                                 │
    verify_gate ────[retry]────► refine_query
          │
          │ [grounded OR max_retries OR refused]
          ▼
    finalize_with_redact  ──► END

Every node records wall-clock latency, tracks token/cost ledger deltas, and
persists thread state via LangGraph's `MemorySaver` checkpointer so runs are
inspectable, auditable, and replayable.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Annotated, Any, Literal, TypedDict

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel, Field

from ..config import Config
from ..ingest.chunk import context_block
from ..llm.client import LLMClient
from ..llm.prompts import ANSWER_SCHEMA, ANSWER_SYSTEM, build_answer_user
from ..models import Answer, Chunk, Citation, Claim
from ..retrieve.index import Retriever
from ..retrieve.multiquery import multi_search
from ..verify.gate import apply_gate
from ..verify.numbers import apply_to_claim, scale_multiplier
from ..verify.quotes import verify_quote
from .kg import FinancialKnowledgeGraph, KGFact


# --------------------------------------------------------------------------- #
# Structured routing schema & LangGraph state
# --------------------------------------------------------------------------- #

class QueryPlan(BaseModel):
    intent: Literal["lookup", "comparison", "trend", "refusal_check"] = Field(
        description="High-level query pattern."
    )
    companies: list[str] = Field(default_factory=list)
    sub_queries: list[str] = Field(default_factory=list)
    needs_kg: bool = True


def _merge_node_trace(left: list[dict], right: list[dict]) -> list[dict]:
    return (left or []) + (right or [])


class TickerAgentState(TypedDict, total=False):
    question: str
    active_query: str
    intent: str
    companies: list[str]
    sub_queries: list[str]
    retrieved_chunk_ids: list[str]
    kg_facts: list[dict]
    raw_generation: dict
    answer_dict: dict
    ungrounded_claims: list[dict]
    retries: int
    max_retries: int
    gate_policy: str
    node_trace: Annotated[list[dict], _merge_node_trace]
    final_rendered: str
    cost_summary: dict


# --------------------------------------------------------------------------- #
# Agent builder
# --------------------------------------------------------------------------- #

class TickerLangGraphAgent:
    """Compiles and runs the stateful LangGraph agent over TICKER + KG."""

    def __init__(
        self,
        retriever: Retriever,
        client: LLMClient,
        cfg: Config,
        kg: FinancialKnowledgeGraph | None = None,
        max_retries: int = 2,
    ) -> None:
        self.r = retriever
        self.client = client
        self.cfg = cfg
        self.kg = kg
        self.max_retries = max_retries
        self.checkpointer = MemorySaver()
        self.graph = self._build_graph()

    # ---------------- nodes ---------------- #

    def _plan_and_route(self, state: TickerAgentState) -> TickerAgentState:
        t0 = time.perf_counter()
        q = state["question"]
        q_low = q.lower()
        companies = self.kg.resolve_companies(q) if self.kg else []

        if any(w in q_low for w in ("compare", "versus", " vs ", "difference between", "higher than")):
            intent = "comparison"
        elif any(w in q_low for w in ("yoy", "qoq", "growth", "trend", "fy25", "fy26", "change")):
            intent = "trend"
        else:
            intent = "lookup"

        sub_queries = [q]
        if intent == "comparison" and len(companies) >= 2:
            sub_queries = [f"{c}: {q}" for c in companies[:3]]

        plan = QueryPlan(intent=intent, companies=companies,
                         sub_queries=sub_queries, needs_kg=bool(self.kg))
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "active_query": q,
            "intent": plan.intent,
            "companies": plan.companies,
            "sub_queries": plan.sub_queries,
            "retries": 0,
            "max_retries": state.get("max_retries", self.max_retries),
            "gate_policy": state.get("gate_policy", self.cfg.get("verification.gate_policy", "redact")),
            "node_trace": [{"node": "plan_and_route", "latency_ms": dt,
                            "intent": plan.intent, "companies": plan.companies}],
        }

    def _retrieve_hybrid_and_kg(self, state: TickerAgentState) -> TickerAgentState:
        t0 = time.perf_counter()
        query = state.get("active_query") or state["question"]
        mode = self.cfg.get("retrieval.mode", "hybrid")
        top_k = int(self.cfg.get("retrieval.top_k", 8))
        pool = int(self.cfg.get("retrieval.pool", 30))
        rrf_k = int(self.cfg.get("retrieval.rrf_k", 60))

        hits = multi_search(
            self.r, query, top_k=top_k, mode=mode, pool=pool, rrf_k=rrf_k,
            max_subs=int(self.cfg.get("retrieval.max_subqueries", 4)),
        )
        chunk_ids = [h.chunk_id for h in hits]

        # Query Knowledge Graph for exact entity-metric-period facts and inject
        # their backing chunks into the candidate pool (provenance-preserving!)
        kg_facts: list[KGFact] = []
        if self.kg is not None:
            kg_facts = self.kg.query_facts(
                query,
                companies=state.get("companies") or None,
                top_k=6,
            )
            for f in kg_facts:
                if f.chunk_id not in chunk_ids and self.r.get(f.chunk_id) is not None:
                    chunk_ids.append(f.chunk_id)

        # Merge with prior chunks on retry so evidence strictly expands
        prev_ids = list(state.get("retrieved_chunk_ids") or [])
        merged_ids: list[str] = []
        for cid in prev_ids + chunk_ids:
            if cid not in merged_ids:
                merged_ids.append(cid)
        merged_ids = merged_ids[: max(top_k + 4, 12)]

        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "retrieved_chunk_ids": merged_ids,
            "kg_facts": [asdict(f) for f in kg_facts],
            "node_trace": [{
                "node": "retrieve_hybrid_and_kg",
                "latency_ms": dt,
                "attempt": state.get("retries", 0) + 1,
                "n_chunks": len(merged_ids),
                "n_kg_facts": len(kg_facts),
            }],
        }

    def _generate_claims(self, state: TickerAgentState) -> TickerAgentState:
        t0 = time.perf_counter()
        chunks: list[Chunk] = [
            c for cid in state.get("retrieved_chunk_ids", [])
            if (c := self.r.get(cid)) is not None
        ]
        blocks = [context_block(c) for c in chunks]

        # Append deterministic KG summary block as an orientation hint (model still
        # must quote verbatim from the real chunk_id excerpts above!).
        kg_facts = state.get("kg_facts") or []
        if kg_facts:
            kg_lines = [
                f"- {f['company']} | {f['metric']} | {f['period']} = {f['value']} "
                f"(source chunk [{f['chunk_id']}], p.{f['page']})"
                for f in kg_facts[:6]
            ]
            blocks.append(
                "STRUCTURED KNOWLEDGE GRAPH HINTS (cite & quote from the source chunk_id above):\n"
                + "\n".join(kg_lines)
            )

        user_prompt = build_answer_user(state["question"], blocks)
        raw = self.client.complete_json(
            ANSWER_SYSTEM,
            user_prompt,
            ANSWER_SCHEMA,
            model=self.cfg.get("generation.model", "gpt-5.6-terra"),
            stage="agent_generate",
            max_tokens=int(self.cfg.get("generation.max_tokens", 3000)),
            temperature=float(self.cfg.get("generation.temperature", 0.0)),
            use_cache=True,
        )
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "raw_generation": raw,
            "node_trace": [{
                "node": "generate_claims",
                "latency_ms": dt,
                "attempt": state.get("retries", 0) + 1,
                "answerable": bool(raw.get("answerable", False)),
                "n_drafted_claims": len(raw.get("claims", [])),
            }],
        }

    def _verify_gate(self, state: TickerAgentState) -> TickerAgentState:
        t0 = time.perf_counter()
        raw = state.get("raw_generation") or {}
        chunk_ids = state.get("retrieved_chunk_ids") or []
        chunks = [c for cid in chunk_ids if (c := self.r.get(cid)) is not None]
        by_id = {c.chunk_id: c for c in chunks}

        ans = Answer(
            question=state["question"],
            status="refused",
            retriever=f"{self.cfg.get('retrieval.mode', 'hybrid')}+kg",
            retrieved=chunk_ids,
            model=self.cfg.get("generation.model", ""),
        )

        ungrounded: list[dict] = []
        if not raw.get("answerable", False) or not raw.get("claims"):
            ans.status = "refused"
            ans.refusal_reason = raw.get("reason_if_not") or "The excerpts do not support an answer."
        else:
            min_words = int(self.cfg.get("verification.min_quote_words", 4))
            cited_ids = {str(i.get("chunk_id", "")).strip().strip("[]") for i in raw["claims"]}
            claims: list[Claim] = []
            for item in raw["claims"]:
                cid = str(item.get("chunk_id", "")).strip().strip("[]")
                quote = str(item.get("quote", "")).strip()
                claim = Claim(text=str(item.get("text", "")).strip(),
                              citation=Citation(chunk_id=cid, quote=quote))
                src = by_id.get(cid)
                if src is None:
                    claim.citation.quote_status = "absent"
                    claim.verdict = "uncited"
                    claim.ungrounded_detail = [{"raw": cid, "status": "bad_chunk_id"}]
                    claims.append(claim)
                    ungrounded.append({"text": claim.text, "reason": "bad_chunk_id"})
                    continue
                if len(quote.split()) < min_words:
                    claim.citation.quote_status = "absent"
                    claim.citation.quote_score = 0.0
                else:
                    status, score = verify_quote(quote, src.text)
                    claim.citation.quote_status = status
                    claim.citation.quote_score = score
                others = [c.text for c in chunks if c.chunk_id != cid and c.chunk_id in cited_ids]
                apply_to_claim(
                    claim,
                    src.text,
                    others,
                    source_scale=scale_multiplier(src.reporting_scale),
                    rel_tol=float(self.cfg.get("verification.rel_tol", 1e-6)),
                    trailing_zero_rounding=bool(self.cfg.get("verification.trailing_zero_rounding", True)),
                )
                if claim.verdict in ("ungrounded", "uncited"):
                    ungrounded.append({
                        "text": claim.text,
                        "verdict": claim.verdict,
                        "detail": claim.ungrounded_detail,
                    })
                claims.append(claim)
            ans.claims = claims
            ans.status = "answered"

        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "answer_dict": asdict(ans),
            "ungrounded_claims": ungrounded,
            "node_trace": [{
                "node": "verify_gate",
                "latency_ms": dt,
                "attempt": state.get("retries", 0) + 1,
                "status": ans.status,
                "ungrounded_count": len(ungrounded),
            }],
        }

    def _should_retry(self, state: TickerAgentState) -> Literal["refine_query", "finalize"]:
        ungrounded = state.get("ungrounded_claims") or []
        retries = int(state.get("retries", 0))
        max_retries = int(state.get("max_retries", self.max_retries))
        if ungrounded and retries < max_retries:
            return "refine_query"
        return "finalize"

    def _refine_query(self, state: TickerAgentState) -> TickerAgentState:
        t0 = time.perf_counter()
        bad = state.get("ungrounded_claims") or []
        # Extract financial terms / numbers from failed claim to widen evidence pool
        terms = []
        for b in bad[:2]:
            toks = re.findall(r"[A-Za-z]{4,}|\d+(?:\.\d+)?%?", b.get("text", ""))
            terms.extend(toks[:6])
        refined = f"{state['question']} {' '.join(terms)}".strip()
        next_retry = int(state.get("retries", 0)) + 1
        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "active_query": refined,
            "retries": next_retry,
            "node_trace": [{
                "node": "refine_query",
                "latency_ms": dt,
                "next_retry": next_retry,
                "refined_query": refined[:140],
            }],
        }

    def _finalize(self, state: TickerAgentState) -> TickerAgentState:
        t0 = time.perf_counter()
        raw = state["answer_dict"]
        ans = Answer(**{k: v for k, v in raw.items() if k not in ("claims", "dropped_claims")})
        for key in ("claims", "dropped_claims"):
            built = []
            for c in raw.get(key, []):
                cit = Citation(**c["citation"])
                built.append(Claim(**{**c, "citation": cit}))
            setattr(ans, key, built)

        policy = state.get("gate_policy", "redact")
        ans = apply_gate(ans, policy)
        cost = self.client.ledger.summary("agent_generate")

        lines = []
        if ans.status in ("refused", "error"):
            lines.append(f"NO ANSWER: {ans.refusal_reason}")
        else:
            for c in ans.claims:
                src = self.r.get(c.citation.chunk_id)
                loc = src.locator() if src else c.citation.chunk_id
                mark = {"grounded": "✓", "derived": "≈"}.get(c.verdict, "?")
                lines.append(f"{mark} {c.text}\n    └─ {loc} [{c.citation.chunk_id}]")
        if ans.dropped_claims:
            lines.append(f"[{len(ans.dropped_claims)} claim(s) redacted after verification]")

        dt = round((time.perf_counter() - t0) * 1000.0, 2)
        return {
            "answer_dict": asdict(ans),
            "final_rendered": "\n".join(lines),
            "cost_summary": cost,
            "node_trace": [{
                "node": "finalize_with_redact",
                "latency_ms": dt,
                "claims_kept": len(ans.claims),
                "claims_redacted": len(ans.dropped_claims),
            }],
        }

    # ---------------- graph compilation ---------------- #

    def _build_graph(self):
        sg = StateGraph(TickerAgentState)
        sg.add_node("plan_and_route", self._plan_and_route)
        sg.add_node("retrieve_hybrid_and_kg", self._retrieve_hybrid_and_kg)
        sg.add_node("generate_claims", self._generate_claims)
        sg.add_node("verify_gate", self._verify_gate)
        sg.add_node("refine_query", self._refine_query)
        sg.add_node("finalize", self._finalize)

        sg.add_edge(START, "plan_and_route")
        sg.add_edge("plan_and_route", "retrieve_hybrid_and_kg")
        sg.add_edge("retrieve_hybrid_and_kg", "generate_claims")
        sg.add_edge("generate_claims", "verify_gate")
        sg.add_conditional_edges(
            "verify_gate",
            self._should_retry,
            {"refine_query": "refine_query", "finalize": "finalize"},
        )
        sg.add_edge("refine_query", "retrieve_hybrid_and_kg")
        sg.add_edge("finalize", END)
        return sg.compile(checkpointer=self.checkpointer)

    def ask(self, question: str, *, thread_id: str = "default",
            gate_policy: str | None = None) -> TickerAgentState:
        init: TickerAgentState = {
            "question": question,
            "max_retries": self.max_retries,
            "gate_policy": gate_policy or self.cfg.get("verification.gate_policy", "redact"),
            "node_trace": [],
        }
        return self.graph.invoke(init, config={"configurable": {"thread_id": thread_id}})


def main() -> None:
    root = Path(__file__).resolve().parents[3]
    ap = argparse.ArgumentParser(description="Run TICKER stateful LangGraph + KG agent.")
    ap.add_argument("--question", required=True)
    ap.add_argument("--provider", default="")
    ap.add_argument("--model", default="")
    ap.add_argument("--thread-id", default="cli-session")
    ap.add_argument("--max-retries", type=int, default=2)
    args = ap.parse_args()

    cfg = Config.load(str(root / "config.yaml"))
    if args.model:
        cfg.data["generation"]["model"] = args.model
    provider = args.provider or cfg.get("generation.provider", "openai")

    chunks_p = root / cfg.get("paths.processed", "data/processed") / "chunks.jsonl"
    index_dir = root / cfg.get("paths.index", "data/index")
    with open(chunks_p, encoding="utf-8") as fh:
        chunks = [Chunk(**json.loads(line)) for line in fh if line.strip()]
    retriever = Retriever.load(str(index_dir), chunks)
    kg = FinancialKnowledgeGraph.build_from_jsonl(chunks_p)
    kg.save_sqlite(index_dir / "kg.sqlite")

    client = LLMClient(
        provider=provider,
        cache_dir=str(root / cfg.get("paths.cache", ".cache/llm")),
        prices=cfg.get("prices"),
    )
    agent = TickerLangGraphAgent(retriever, client, cfg, kg=kg, max_retries=args.max_retries)
    out = agent.ask(args.question, thread_id=args.thread_id)

    print("=== ANSWER ===")
    print(out["final_rendered"])
    print("\n=== KG FACTS SURFACE ===")
    for f in (out.get("kg_facts") or [])[:5]:
        print(f"  - {f['company']} | {f['metric']} | {f['period']} = {f['value']} ({f['chunk_id']})")
    print("\n=== LANGGRAPH NODE TRACE ===")
    for step in out.get("node_trace", []):
        print(" ", json.dumps(step))
    print("\n=== COST SUMMARY ===")
    print(json.dumps(out.get("cost_summary", {}), indent=2))


if __name__ == "__main__":
    main()
