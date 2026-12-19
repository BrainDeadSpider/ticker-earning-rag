"""Everything that produces a number.

Five things get measured, and they are chosen so that no single one of them can
be gamed without visibly wrecking another:

* **Retrieval** — Recall@k / MRR / nDCG per retriever, paired-bootstrapped so a
  hybrid-beats-BM25 claim has an interval attached instead of a vibe.
* **Answer quality** — judge labels on the core suite, with the judge calibrated
  against human grades on a held-out split.
* **Grounding** — ungrounded-numeral rate before and after the gate, plus how
  many claims the gate destroyed to get there.
* **Abstention** — refusal on unanswerable questions *and* false refusal on
  answerable ones. Either alone is trivially gamed: refuse everything and score
  100% on hallucination; refuse nothing and score 100% on coverage.
* **Cost and latency** — per query, by stage.
"""

from __future__ import annotations

import os
from dataclasses import asdict

import yaml

from evalkit.calibration import agreement, interpret_kappa, split_items
from evalkit.metrics import (bootstrap_ci, mrr, ndcg_at_k, paired_bootstrap,
                             prf, recall_at_k)
from evalkit.report import ci, confusion_table, section, table
from evalkit.runner import LLMJudge, grade_records, records_to_jsonl, run_suite
from evalkit.types import EvalItem, SystemOutput

from .answer import TickerQA
from .llm.prompts import JUDGE_SCHEMA, JUDGE_SYSTEM, build_judge_user
from .models import Chunk
from .verify.gate import verification_stats

SUITES = ("core", "refusal", "adversarial")


# --------------------------------------------------------------------------- #
# Eval set
# --------------------------------------------------------------------------- #

def load_items(path: str, chunks: list[Chunk]) -> list[EvalItem]:
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    items: list[EvalItem] = []
    for q in raw.get("questions", []):
        relevant = _resolve_gold(q.get("gold_pages", []), chunks)
        items.append(EvalItem(
            id=str(q["id"]), query=q["question"],
            reference=q.get("reference", "") or "",
            suite=q.get("suite", "core"),
            answerable=bool(q.get("answerable", q.get("suite", "core") == "core")),
            relevant=relevant,
            tags=q.get("tags", []) or [],
            labels={"gold_pages": q.get("gold_pages", []),
                    "premise_false": bool(q.get("premise_false", False)),
                    "note": q.get("note", "")},
        ))
    return items


def _resolve_gold(gold_pages: list[dict], chunks: list[Chunk]) -> set[str]:
    """Humans label (document, page); the system retrieves chunks. Labelling at
    page level keeps annotation cheap enough that the eval set actually gets
    built, and re-resolves automatically when the chunker changes."""
    out: set[str] = set()
    for g in gold_pages or []:
        doc = str(g.get("doc") or "").lower()
        pages = set(g.get("pages", []))
        for c in chunks:
            # Case-insensitive: `tcsQ4` and `tcsq4` are the same document. An
            # exact match here fails silently — the question keeps its gold_pages,
            # resolves to zero chunks, and Recall@k reads 0.0 for a retriever that
            # actually worked. A metric that can be zeroed by a capital letter is
            # a metric you cannot trust.
            if c.doc_id.lower() != doc:
                continue
            span = set(range(c.page_start, c.page_end + 1))
            if not pages or (span & pages):
                out.add(c.chunk_id)
    return out


def load_human_grades(path: str) -> dict[str, str]:
    if not os.path.exists(path):
        return {}
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    grades = raw.get("grades", raw)
    return {str(k): str(v).upper() for k, v in grades.items()
            if isinstance(v, str) and v.strip()}


# --------------------------------------------------------------------------- #
# System adapter
# --------------------------------------------------------------------------- #

def make_system(qa: TickerQA, mode: str, gate_policy: str):
    def system(item: EvalItem) -> SystemOutput:
        ans = qa.ask(item.query, mode=mode, gate_policy=gate_policy)
        evidence = []
        for c in ans.claims + ans.dropped_claims:
            src = qa.r.get(c.citation.chunk_id)
            if src:
                evidence.append(f"[{src.chunk_id}] {src.locator()}\n{src.text[:900]}")
        return SystemOutput(
            item_id=item.id, text=ans.to_text(), retrieved=ans.retrieved,
            # An error is NOT a refusal. Counting it as one inflates the
            # correct-refusal rate on unanswerable items and the false-refusal
            # rate on answerable ones — a broken pipeline would score as a
            # cautious system.
            refused=(ans.status == "refused"),
            error=(ans.refusal_reason or "generation failed"
                   if ans.status == "error" else ""),
            evidence=evidence[:6], meta={"answer": asdict(ans)})
    return system


def _answers(records) -> list:
    from .models import Answer, Citation, Claim
    out = []
    for r in records:
        raw = r.output.meta.get("answer")
        if not raw:
            continue
        a = Answer(**{k: v for k, v in raw.items()
                      if k not in ("claims", "dropped_claims")})
        for key in ("claims", "dropped_claims"):
            built = []
            for c in raw.get(key, []):
                cit = Citation(**c["citation"])
                built.append(Claim(**{**c, "citation": cit}))
            setattr(a, key, built)
        out.append(a)
    return out


# --------------------------------------------------------------------------- #
# Measurements
# --------------------------------------------------------------------------- #

def _page_key(c) -> tuple[str, int]:
    return (c.doc_id.lower(), c.page_start)


def _pages_of(chunk_ids, by_id) -> list[tuple[str, int]]:
    """Rank list of distinct source pages, in the order they were retrieved.

    Scoring happens at the granularity the gold labels are written at. The
    labels say (document, page); the retriever returns chunks; so the ranked
    list is projected onto pages and deduplicated, keeping first appearance.
    """
    out, seen = [], set()
    for cid in chunk_ids:
        c = by_id.get(cid)
        if c is None:
            continue
        for pg in range(c.page_start, c.page_end + 1):
            k = (c.doc_id.lower(), pg)
            if k not in seen:
                seen.add(k)
                out.append(k)
    return out


def retrieval_ablation(qa: TickerQA, items: list[EvalItem],
                       modes=("bm25", "dense", "hybrid"), ks=(1, 5, 10)) -> dict:
    """Retrieval metrics, scored at page granularity.

    Why not chunk granularity
    -------------------------
    `_resolve_gold` expands a labelled page into *every chunk overlapping it*,
    and `recall_at_k` then divides by the size of that set. So a page that
    chunks into twelve pieces caps Recall@5 at 5/12 = 0.42 for a retriever that
    put the right page in every one of its top five slots. The metric is a
    function of chunk size, not of retrieval quality.

    That is not hypothetical here. After the ingest rewrite the annual reports
    chunk far more finely — reliance_annual_mdna is 95 chunks over 14 pages,
    kotak_annual_mdna 218 over 49 — and Recall@5 fell across all three
    retrievers at once, which is the signature of a moving denominator rather
    than a regression. The reported 0.33-0.46 was sitting on the ceiling.

    A gold label of "the answer is on page 281" asserts one thing: the system
    should surface page 281. Whether the ingest layer cut that page into three
    pieces or thirty is a chunking decision, and a retrieval metric that moves
    when it changes cannot be compared across builds — including against the
    numbers already written into an earlier report.

    Scoring at page level makes the annotation and the metric agree, and makes
    the retrieval figures comparable across any future chunker change.
    """
    scored = [i for i in items if i.relevant]
    by_id = getattr(qa.r, "by_id", {}) or {}
    per_mode: dict[str, dict] = {}
    per_item: dict[str, list[float]] = {}

    # Gold, projected onto pages. Falls back to the chunk-level set if the
    # chunk index is unavailable, so this can never silently score against an
    # empty gold set.
    gold_pages: dict[str, set] = {}
    for it in scored:
        g = {(str(gp.get("doc", "")).lower(), pg)
             for gp in (it.labels.get("gold_pages") or [])
             for pg in (gp.get("pages") or [])}
        if not g:
            g = set(_pages_of(sorted(it.relevant), by_id))
        gold_pages[it.id] = g or set(it.relevant)

    for mode in modes:
        rows = {f"recall@{k}": [] for k in ks}
        rows["mrr"] = []
        rows["ndcg@10"] = []
        for it in scored:
            hits = qa.r.search(it.query, top_k=max(ks), mode=mode,
                               pool=qa.cfg.get("retrieval.pool", 30))
            ranked_chunks = [h.chunk_id for h in hits]
            gold = gold_pages[it.id]
            ranked = _pages_of(ranked_chunks, by_id) if by_id else ranked_chunks
            if not ranked:                      # index missing: score as before
                ranked, gold = ranked_chunks, it.relevant
            for k in ks:
                rows[f"recall@{k}"].append(recall_at_k(ranked, gold, k))
            rows["mrr"].append(mrr(ranked, gold))
            rows["ndcg@10"].append(ndcg_at_k(ranked, gold, 10))
        per_mode[mode] = {m: bootstrap_ci(v) for m, v in rows.items()}
        per_item[mode] = rows[f"recall@{min(5, max(ks))}"]

    comparisons = {}
    if "hybrid" in per_item and "bm25" in per_item:
        comparisons["hybrid_vs_bm25"] = paired_bootstrap(per_item["hybrid"],
                                                         per_item["bm25"])
    if "hybrid" in per_item and "dense" in per_item:
        comparisons["hybrid_vs_dense"] = paired_bootstrap(per_item["hybrid"],
                                                          per_item["dense"])
    if "dense" in per_item and "bm25" in per_item:
        comparisons["dense_vs_bm25"] = paired_bootstrap(per_item["dense"],
                                                        per_item["bm25"])
    return {"n_items": len(scored), "per_mode": per_mode,
            "comparisons": comparisons}


def abstention_metrics(records) -> dict:
    """Two-sided by construction. `y_true` is 'this question is unanswerable';
    `y_pred` is 'the system refused'. Precision is 'when it refused, was it
    right'; recall is 'did it refuse everything it should have'."""
    errored = [r for r in records if r.output.error]
    records = [r for r in records if not r.output.error]
    y_true = [not r.item.answerable for r in records]
    y_pred = [r.output.refused for r in records]
    m = prf(y_true, y_pred)
    m["errors_excluded"] = len(errored)
    m["errored_items"] = [r.item.id for r in errored][:20]
    answerable = [r for r in records if r.item.answerable]
    unanswerable = [r for r in records if not r.item.answerable]
    m["false_refusal_rate"] = round(
        sum(1 for r in answerable if r.output.refused) / len(answerable), 4
    ) if answerable else 0.0
    m["correct_refusal_rate"] = round(
        sum(1 for r in unanswerable if r.output.refused) / len(unanswerable), 4
    ) if unanswerable else 0.0
    m["n_answerable"] = len(answerable)
    m["n_unanswerable"] = len(unanswerable)
    return m


def judge_distribution(records, grader_name: str) -> dict:
    dist: dict[str, int] = {}
    errored = sum(1 for r in records if r.output.error)
    records = [r for r in records if not r.output.error]
    for r in records:
        g = r.grades.get(grader_name)
        if g:
            dist[g.label] = dist.get(g.label, 0) + 1
    n = sum(dist.values()) or 1
    return {"counts": dist, "n": n, "errors_excluded": errored,
            "correct_rate": round(dist.get("CORRECT", 0) / n, 4),
            "correct_or_partial": round(
                (dist.get("CORRECT", 0) + dist.get("PARTIAL", 0)) / n, 4)}


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #

def build_report(ctx: dict) -> str:
    p: list[str] = ["# TICKER — evaluation report", ""]
    p.append(f"_Generated by `ticker report`. Corpus: {ctx['n_docs']} documents, "
             f"{ctx['n_chunks']} chunks. Encoder: `{ctx['encoder']}`. "
             f"Generator: `{ctx['gen_model']}`. Judge: `{ctx['judge_model']}`._")
    p.append("")
    p.append("> Every interval is a 2,000-sample percentile bootstrap over items. "
             "The suite is small by design (depth over breadth), so the intervals "
             "are wide — read them, not just the point estimates.")

    # Retrieval
    ab = ctx.get("retrieval")
    if ab and ab["n_items"]:
        rows = []
        for mode, mm in ab["per_mode"].items():
            rows.append([mode] + [ci(*mm[m]) for m in
                                  ("recall@1", "recall@5", "recall@10", "mrr", "ndcg@10")])
        body = table(["retriever", "Recall@1", "Recall@5", "Recall@10", "MRR", "nDCG@10"],
                     rows)
        comp = ab.get("comparisons", {})
        if comp:
            crows = [[k.replace("_", " "), v.get("delta"),
                      f"[{v.get('ci_low')}, {v.get('ci_high')}]",
                      v.get("p_a_better"), v.get("n_pairs")] for k, v in comp.items()]
            body += "\n\n" + table(
                ["paired comparison (Recall@5)", "Δ mean", "95% CI", "P(A>B)", "n"],
                crows)
        p.append(section(f"1. Retrieval ({ab['n_items']} labelled questions)", body))

    # Answer quality
    if ctx.get("quality"):
        rows = []
        for policy, q in ctx["quality"].items():
            c = q["dist"]["counts"]
            rows.append([policy, q["dist"]["n"], c.get("CORRECT", 0),
                         c.get("PARTIAL", 0), c.get("INCORRECT", 0),
                         c.get("REFUSED", 0), q["dist"]["correct_rate"],
                         q["dist"]["correct_or_partial"]])
        p.append(section(
            "2. Answer quality on the core suite (judge-graded)",
            table(["gate policy", "n", "CORRECT", "PARTIAL", "INCORRECT",
                   "REFUSED", "correct", "correct+partial"], rows)
            + "\n\n_`annotate` is the ungated baseline: it is what the model would "
              "have returned with no verification in the serving path._"))

    # Grounding
    if ctx.get("grounding"):
        rows = []
        for policy, s in ctx["grounding"].items():
            rows.append([policy, s["claims_drafted"], s["claims_returned"],
                         s["claim_retention"], s["numerals_drafted"],
                         s["ungrounded_rate_pre_gate"],
                         s["ungrounded_rate_post_gate"],
                         s["derived_numerals"], s.get("periods_unstated", 0),
                         s["uncited_claims"]])
        p.append(section(
            "3. Number grounding and the cost of the gate",
            table(["gate policy", "claims drafted", "claims returned", "retention",
                   "numerals", "ungrounded pre-gate", "ungrounded post-gate",
                   "derived", "periods unstated", "uncited claims"], rows)
            + "\n\n_Retention is the price of the ungrounded-rate reduction. A gate "
              "that drops everything reports a perfect grounding rate; the two "
              "columns have to be read together._"
            + "\n\n_`numerals` counts quantities only. Fiscal periods are checked "
              "separately and reported as `periods unstated`: a claim saying "
              "\"12.4% growth in Q4 FY26\" against a source saying \"during the "
              "quarter\" has named a period the source did not, which is worth "
              "surfacing but is not a fabricated figure. Treating periods as "
              "quantities marked correct answers as hallucinations._"))

    # Abstention
    if ctx.get("abstention"):
        a = ctx["abstention"]
        p.append(section(
            "4. Abstention behaviour",
            table(["metric", "value"], [
                ["questions the corpus can answer", a["n_answerable"]],
                ["questions it cannot (out-of-corpus + false-premise)", a["n_unanswerable"]],
                ["correct refusal rate (on unanswerable)", a["correct_refusal_rate"]],
                ["false refusal rate (on answerable)", a["false_refusal_rate"]],
                ["abstention precision", a["precision"]],
                ["abstention recall", a["recall"]],
                ["abstention F1", a["f1"]],
            ]) + "\n\n_Reported as a pair. A system that refuses everything scores "
                 "1.00 correct-refusal and is useless; the false-refusal column is "
                 "what stops that from looking like a win._"))

    # Calibration
    if ctx.get("calibration"):
        blocks = []
        for split, agr in ctx["calibration"].items():
            if not agr or not agr.get("n"):
                continue
            blocks.append(
                f"**{split}** (n={agr['n']}) — raw agreement "
                f"{ci(agr['raw_agreement'], *agr['raw_ci'], pct=True)}, "
                f"Cohen's κ {ci(agr['cohens_kappa'], *agr['kappa_ci'])} "
                f"→ _{interpret_kappa(agr['cohens_kappa'])}_\n\n"
                + confusion_table(agr["confusion"], agr["labels"]))
        if blocks:
            p.append(section(
                "5. Judge calibration against human grades",
                "\n\n".join(blocks)
                + "\n\n_The rubric was iterated against the **dev** split. The number "
                  "that counts is the **holdout** one, which the rubric never saw._"))

    # Cost
    if ctx.get("cost"):
        c = ctx["cost"]
        rows = [[k] + [v.get(m) for m in ("n", "input_tokens", "output_tokens",
                                          "cost_usd", "cost_usd_list",
                                          "cost_per_call_list", "latency_p50_ms",
                                          "latency_p95_ms", "cache_hit_rate")]
                for k, v in c.items() if v.get("n")]
        p.append(section(
            "6. Cost and latency",
            table(["stage", "calls", "in tok", "out tok", "USD spent",
                   "USD list", "USD/call", "p50 ms", "p95 ms", "cache hit"], rows)
            + "\n\n_`USD spent` is actual spend on this run; cache hits cost nothing, "
              "so it falls toward zero on re-runs. `USD list` prices every call as "
              "if it were fresh — that is the figure to quote for cost per query. "
              "Latency percentiles exclude cache hits._"))

    if ctx.get("errors"):
        rows = [[e["id"], str(e["detail"])[:110]] for e in ctx["errors"][:10]]
        p.append(section(
            "0. PIPELINE ERRORS — read this first",
            table(["item", "error"], rows, align="ll")
            + "\n\n_These items never reached the model. They are excluded from "
              "every metric below, because a failed request is not a wrong answer "
              "and scoring it as one understates the system._"))

    if ctx.get("failures"):
        rows = [[f["id"], f["kind"], f["detail"][:120]] for f in ctx["failures"][:12]]
        p.append(section("7. Failure log",
                         table(["item", "kind", "detail"], rows, align="lll")
                         + "\n\n_Kept in the report on purpose. A RAG eval with no "
                           "failure log is an eval that was not read._"))
    return "\n".join(p)
