"""End to end, over real PDFs, with no API key.

This runs the actual pipeline — pdfplumber parsing a real PDF file, segmentation,
chunking, BM25 and dense indexing, generation, verification, gating — against the
synthetic fixtures. The fixtures are fake documents; the pipeline exercising them
is not.

The test that matters is `test_hallucinated_figure_is_blocked`. Everything else in
this repo is scaffolding around the claim that the gate stops a fabricated number
from reaching a user. This is where that claim is checked.
"""

import os
import subprocess
import sys

import pytest

from ticker.config import Config
from ticker.answer import TickerQA
from ticker.ingest.chunk import chunk_document
from ticker.ingest.pdf_parse import parse_pdf
from ticker.ingest.segment import segment
from ticker.llm.client import LLMClient
from ticker.models import DocMeta
from ticker.retrieve.index import Retriever

FIXTURES = os.path.join(os.path.dirname(__file__), "fixtures")


@pytest.fixture(scope="module")
def chunks():
    if not os.path.exists(os.path.join(FIXTURES, "acme_q2fy25_call.pdf")):
        subprocess.run([sys.executable, "scripts/make_fixtures.py", FIXTURES],
                       check=True)
    metas = [
        DocMeta(doc_id="acme_q2fy25_call", company="Acme Chemicals Limited",
                ticker="ACME", doc_type="earnings_call", fiscal_period="Q2 FY25",
                period_end="2024-09-30", source_url="synthetic://fixture",
                path=os.path.join(FIXTURES, "acme_q2fy25_call.pdf")),
        DocMeta(doc_id="borl_q2fy25_call", company="Borealis Retail Limited",
                ticker="BORL", doc_type="earnings_call", fiscal_period="Q2 FY25",
                period_end="2024-09-30", source_url="synthetic://fixture",
                path=os.path.join(FIXTURES, "borealis_q2fy25_call.pdf")),
    ]
    out = []
    for m in metas:
        blocks, rep = parse_pdf(m)
        assert rep.pages > 0 and not rep.needs_ocr
        out.extend(chunk_document(segment(blocks, m.doc_type, ["Rohan Malhotra"]), m))
    return out


@pytest.fixture(scope="module")
def retriever(chunks):
    return Retriever(chunks, "tfidf-svd:64")


def qa_with(retriever, mode):
    cfg = Config.load(None)
    cfg.data["generation"]["provider"] = "mock"
    client = LLMClient(provider="mock", cache_dir=".cache/test", mock_mode=mode)
    return TickerQA(retriever, client, cfg)


# --------------------------------------------------------------------------- #

def test_ingest_produces_usable_chunks(chunks):
    assert len(chunks) > 8
    assert any(c.kind == "table" for c in chunks), "table extraction produced nothing"
    assert any(c.section == "Q&A" for c in chunks), "Q&A section never detected"
    assert all(c.company and c.fiscal_period for c in chunks), "metadata lost"


def test_retrieval_finds_the_revenue_chunk(retriever):
    for mode in ("bm25", "dense", "hybrid"):
        hits = retriever.search("consolidated revenue for the quarter", top_k=5,
                                mode=mode)
        assert hits, f"{mode} returned nothing"
        texts = " ".join(retriever.get(h.chunk_id).text for h in hits)
        assert "1,23,456" in texts, f"{mode} missed the revenue figure"


def test_exact_figures_favour_lexical_retrieval(retriever):
    """Rare exact tokens are where BM25 earns its place: the finance-aware
    tokenizer collapses 1,23,456 and 123456 to the same term."""
    hits = retriever.search("1,23,456 crore", top_k=3, mode="bm25")
    assert "1,23,456" in retriever.get(hits[0].chunk_id).text


def test_metadata_filter_scopes_to_one_company(retriever):
    hits = retriever.search("revenue for the quarter", top_k=5, mode="hybrid",
                            filters={"ticker": "BORL"})
    assert hits and all(retriever.get(h.chunk_id).ticker == "BORL" for h in hits)


def test_grounded_answer_is_returned_with_a_citation(retriever):
    qa = qa_with(retriever, "extractive")
    ans = qa.ask("What was Acme's consolidated revenue this quarter?",
                 gate_policy="redact")
    assert ans.status in ("answered", "partial")
    assert ans.claims
    c = ans.claims[0]
    assert c.citation.quote_status in ("exact", "near")
    assert c.verdict in ("grounded", "derived")
    assert retriever.get(c.citation.chunk_id) is not None


@pytest.mark.parametrize("policy,expected", [("redact", "refused"), ("strict", "refused")])
def test_hallucinated_figure_is_blocked(retriever, policy, expected):
    """The load-bearing test. The mock cites a genuine excerpt and perturbs one
    digit — a confident, well-cited, wrong number, which is exactly the failure
    mode a citation-only system ships happily."""
    qa = qa_with(retriever, "hallucinating")
    ans = qa.ask("What was Acme's consolidated revenue this quarter?",
                 gate_policy=policy)
    assert ans.status == expected
    assert ans.dropped_claims, "the fabricated figure was not caught"
    assert any(c.verdict == "ungrounded" for c in ans.dropped_claims)


def test_annotate_policy_would_have_shipped_it(retriever):
    """The counterfactual that makes the gate's value measurable: with no gate,
    the same fabricated figure reaches the user."""
    qa = qa_with(retriever, "hallucinating")
    ans = qa.ask("What was Acme's consolidated revenue this quarter?",
                 gate_policy="annotate")
    assert ans.status == "answered" and ans.claims
    assert any(c.verdict == "ungrounded" for c in ans.claims)


def test_timings_are_recorded_per_stage(retriever):
    qa = qa_with(retriever, "extractive")
    ans = qa.ask("What was the EBITDA margin?")
    assert {"retrieve_ms", "generate_ms", "verify_ms"} <= set(ans.timings_ms)


def test_index_round_trips_through_disk(retriever, chunks, tmp_path):
    path = str(tmp_path / "idx")
    retriever.save(path)
    loaded = Retriever.load(path, chunks)
    a = [h.chunk_id for h in retriever.search("EBITDA margin", top_k=5)]
    b = [h.chunk_id for h in loaded.search("EBITDA margin", top_k=5)]
    assert a == b
