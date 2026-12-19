"""Stateful LangGraph + Knowledge Graph extension for TICKER.

Built as a clean, additive agentic layer on top of TICKER's verified RAG stack
(never altering core `reports/REPORT.md` CV benchmarks):

* `kg.py`    — Deterministic Financial Knowledge Graph (NetworkX + SQLite)
               linking Companies, Metrics, Fiscal Periods, Speakers, and
               cited Document Pages from parsed earnings calls & MD&A tables.
* `graph.py` — LangGraph `StateGraph` orchestrating intent routing, Hybrid +
               Knowledge Graph retrieval, Pydantic-validated claim generation,
               number/quote verification, bounded self-correcting retry cycles,
               checkpointer state persistence, and per-node cost/latency tracing.
"""
