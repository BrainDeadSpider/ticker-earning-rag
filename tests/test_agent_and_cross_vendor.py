"""Tests for TICKER's cross-vendor LLM client, Knowledge Graph, and LangGraph agent."""

from __future__ import annotations

import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ticker.agent.graph import TickerLangGraphAgent
from ticker.agent.kg import FinancialKnowledgeGraph, extract_facts_from_chunk
from ticker.config import Config
from ticker.llm.client import LLMClient, PROVIDERS
from ticker.models import Chunk
from ticker.retrieve.index import Retriever


def _sample_chunks() -> list[dict]:
    return [
        {
            "chunk_id": "eternal_annual_mdna#c0007",
            "doc_id": "eternal_annual_mdna",
            "text": (
                "Delivery and related charges - FY26 = 9,065; INR crore FY25 = 5,728\n"
                "Advertisement and sales promotion - FY26 = 3,350; INR crore FY25 = 1,972\n"
                "Total expenses - FY26 = 19,453; INR crore FY25 = 11,483"
            ),
            "page_start": 3,
            "page_end": 3,
            "section": "MD&A",
            "speaker": None,
            "role": None,
            "kind": "table",
            "n_tokens": 80,
            "company": "Eternal Limited",
            "ticker": "ETERNAL",
            "fiscal_period": "FY26",
            "doc_type": "annual_mdna",
            "reporting_scale": "crore",
        },
        {
            "chunk_id": "kotak_annual_mdna#c0010",
            "doc_id": "kotak_annual_mdna",
            "text": (
                "Book Value Per Share (INR) - FY 2025-26 = 668.0; FY 2024-25 = 623.1\n"
                "Net Interest Margin - FY 2025-26 = 4.60%; FY 2024-25 = 4.96%"
            ),
            "page_start": 12,
            "page_end": 12,
            "section": "MD&A",
            "speaker": "Ashok Vaswani",
            "role": "management",
            "kind": "table",
            "n_tokens": 60,
            "company": "Kotak Mahindra Bank",
            "ticker": "KOTAKBANK",
            "fiscal_period": "FY26",
            "doc_type": "annual_mdna",
            "reporting_scale": "crore",
        },
    ]


def test_cross_vendor_providers_registered(tmp_path):
    assert "gemini" in PROVIDERS
    assert "anthropic" in PROVIDERS
    assert "openai" in PROVIDERS
    assert "openai_compat" in PROVIDERS

    # Mocked Gemini client round-trip (no network call)
    client = LLMClient(provider="mock", cache_dir=str(tmp_path / "cache"))
    client.provider = "gemini"

    class _FakeModels:
        def generate_content(self, model, contents, config):
            return SimpleNamespace(
                text=json.dumps({"label": "CORRECT", "reason": "Matches source figures."}),
                usage_metadata=SimpleNamespace(prompt_token_count=120, candidates_token_count=25),
            )

    client._client = SimpleNamespace(models=_FakeModels())
    out = client.complete_json(
        "sys", "usr", {"type": "object"}, model="gemini-2.5-flash", stage="judge"
    )
    assert out["label"] == "CORRECT"
    summary = client.ledger.summary("judge")
    assert summary["n"] == 1
    assert summary["input_tokens"] == 120
    assert summary["output_tokens"] == 25


def test_knowledge_graph_extracts_and_queries(tmp_path):
    chunks = _sample_chunks()
    facts = extract_facts_from_chunk(chunks[0])
    assert len(facts) >= 4
    assert any(f.metric.startswith("Delivery") and f.period == "FY26" and f.value == "9,065" for f in facts)

    kg = FinancialKnowledgeGraph.build_from_chunks(chunks)
    st = kg.stats()
    assert st["companies"] == 2
    assert st["facts"] >= 6

    db_path = kg.save_sqlite(tmp_path / "kg.sqlite")
    assert db_path.exists() and db_path.stat().st_size > 0

    hits = kg.query_facts("What were Eternal delivery charges in FY26?")
    assert hits and hits[0].company == "Eternal Limited"
    assert hits[0].value == "9,065"

    multi = kg.multi_hop_compare("Kotak Mahindra Bank", "Book Value")
    assert len(multi) == 2


def test_langgraph_agent_grounded_and_retry_cycle(tmp_path):
    raw_chunks = _sample_chunks()
    chunks = [Chunk(**c) for c in raw_chunks]
    retriever = Retriever(chunks, encoder_spec="tfidf-svd:8")
    kg = FinancialKnowledgeGraph.build_from_chunks(raw_chunks)
    cfg = Config()
    cfg.data["generation"]["model"] = "mock"
    cfg.data["retrieval"]["mode"] = "bm25"

    # 1. Grounded path: zero retries
    client_ok = LLMClient(provider="mock", cache_dir=str(tmp_path / "c1"), mock_mode="extractive")
    agent_ok = TickerLangGraphAgent(retriever, client_ok, cfg, kg=kg, max_retries=2)
    res_ok = agent_ok.ask("What were Eternal delivery charges in FY26?", thread_id="t-ok")
    nodes_ok = [s["node"] for s in res_ok["node_trace"]]
    assert nodes_ok[0] == "plan_and_route"
    assert nodes_ok[-1] == "finalize_with_redact"
    assert res_ok["retries"] == 0
    assert len(res_ok["kg_facts"]) >= 1

    # 2. Hallucinating path: must cycle through refine_query and terminate at max_retries
    client_bad = LLMClient(provider="mock", cache_dir=str(tmp_path / "c2"), mock_mode="hallucinating")
    agent_bad = TickerLangGraphAgent(retriever, client_bad, cfg, kg=kg, max_retries=2)
    res_bad = agent_bad.ask("What were Eternal delivery charges in FY26?", thread_id="t-bad")
    nodes_bad = [s["node"] for s in res_bad["node_trace"]]
    assert nodes_bad.count("refine_query") == 2
    assert res_bad["retries"] == 2
    assert nodes_bad[-1] == "finalize_with_redact"
