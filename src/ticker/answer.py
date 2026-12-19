"""retrieve -> generate -> verify -> gate.

Four stages, each timed separately, because "how long does a query take?" is a
question about which stage, and a system that cannot answer that has not been
measured — it has been observed.
"""

from __future__ import annotations

import time

from .config import Config
from .ingest.chunk import context_block
from .llm.client import LLMClient
from .llm.prompts import ANSWER_SCHEMA, ANSWER_SYSTEM, build_answer_user
from .models import Answer, Chunk, Citation, Claim
from .retrieve.index import Retriever
from .retrieve.multiquery import multi_search
from .verify.gate import apply_gate
from .verify.numbers import apply_to_claim, scale_multiplier
from .verify.quotes import verify_quote


class TickerQA:
    def __init__(self, retriever: Retriever, client: LLMClient, cfg: Config):
        self.r = retriever
        self.client = client
        self.cfg = cfg

    # ------------------------------------------------------------------ #

    def ask(self, question: str, *, mode: str | None = None,
            top_k: int | None = None, gate_policy: str | None = None,
            filters: dict | None = None, use_cache: bool = True) -> Answer:
        cfg = self.cfg
        mode = mode or cfg.get("retrieval.mode", "hybrid")
        top_k = top_k or cfg.get("retrieval.top_k", 8)
        policy = gate_policy or cfg.get("verification.gate_policy", "redact")
        timings: dict[str, float] = {}

        # 1. retrieve --------------------------------------------------- #
        t0 = time.perf_counter()
        # Comparison questions need two facts, and one query vector sits
        # between them: all top_k slots fill from whichever side the wording
        # emphasises, and the model then refuses honestly for want of the other
        # half. `multi_search` splits the question, retrieves per side and fuses
        # by rank. Non-comparative questions take the original path untouched.
        if cfg.get("retrieval.multi_query", True):
            hits = multi_search(self.r, question, top_k=top_k, mode=mode,
                                pool=cfg.get("retrieval.pool", 30),
                                rrf_k=cfg.get("retrieval.rrf_k", 60),
                                filters=filters,
                                max_subs=cfg.get("retrieval.max_subqueries", 4))
        else:
            hits = self.r.search(question, top_k=top_k, mode=mode,
                                 pool=cfg.get("retrieval.pool", 30),
                                 rrf_k=cfg.get("retrieval.rrf_k", 60),
                                 filters=filters)
        chunks: list[Chunk] = [self.r.get(h.chunk_id) for h in hits]
        chunks = [c for c in chunks if c is not None]
        timings["retrieve_ms"] = (time.perf_counter() - t0) * 1000

        ans = Answer(question=question, status="refused", retriever=mode,
                     retrieved=[c.chunk_id for c in chunks],
                     model=cfg.get("generation.model", ""))
        if not chunks:
            ans.refusal_reason = "Retrieval returned no excerpts for this question."
            ans.timings_ms = {k: round(v, 1) for k, v in timings.items()}
            return ans

        # 2. generate --------------------------------------------------- #
        t0 = time.perf_counter()
        user = build_answer_user(question, [context_block(c) for c in chunks])
        try:
            raw = self.client.complete_json(
                ANSWER_SYSTEM, user, ANSWER_SCHEMA,
                model=cfg.get("generation.model"), stage="generate",
                max_tokens=cfg.get("generation.max_tokens", 3000),
                temperature=cfg.get("generation.temperature", 0.0),
                use_cache=use_cache)
        except Exception as e:                                   # noqa: BLE001
            ans.status = "error"
            ans.refusal_reason = f"generation failed: {e}"
            ans.timings_ms = {k: round(v, 1) for k, v in timings.items()}
            return ans
        timings["generate_ms"] = (time.perf_counter() - t0) * 1000

        if not raw.get("answerable", False) or not raw.get("claims"):
            ans.status = "refused"
            ans.refusal_reason = (raw.get("reason_if_not")
                                  or "The excerpts do not support an answer.")
            ans.gate_policy = policy
            ans.timings_ms = {k: round(v, 1) for k, v in timings.items()}
            ans.usage = self.client.ledger.summary("generate")
            return ans

        # 3. verify ----------------------------------------------------- #
        t0 = time.perf_counter()
        by_id = {c.chunk_id: c for c in chunks}
        claims: list[Claim] = []
        min_words = cfg.get("verification.min_quote_words", 4)

        for item in raw["claims"]:
            cid = str(item.get("chunk_id", "")).strip().strip("[]")
            quote = str(item.get("quote", "")).strip()
            claim = Claim(text=str(item.get("text", "")).strip(),
                          citation=Citation(chunk_id=cid, quote=quote))
            src = by_id.get(cid)

            if src is None:
                claim.citation.quote_status = "absent"
                claim.verdict = "uncited"
                claim.ungrounded_detail = [
                    {"raw": cid, "status": "bad_chunk_id",
                     "note": "cited an excerpt that was not retrieved"}]
                claims.append(claim)
                continue

            if len(quote.split()) < min_words:
                claim.citation.quote_status = "absent"
                claim.citation.quote_score = 0.0
            else:
                status, score = verify_quote(quote, src.text)
                claim.citation.quote_status = status
                claim.citation.quote_score = score

            others = [c.text for c in chunks
                      if c.chunk_id != cid and c.chunk_id in
                      {str(i.get("chunk_id", "")).strip().strip("[]")
                       for i in raw["claims"]}]
            apply_to_claim(claim, src.text, others,
                           source_scale=scale_multiplier(src.reporting_scale),
                           rel_tol=cfg.get("verification.rel_tol", 1e-6),
                           trailing_zero_rounding=cfg.get(
                               "verification.trailing_zero_rounding", True))
            claims.append(claim)

        ans.claims = claims
        ans.status = "answered"
        timings["verify_ms"] = (time.perf_counter() - t0) * 1000

        # 4. gate ------------------------------------------------------- #
        ans = apply_gate(ans, policy)
        ans.timings_ms = {k: round(v, 1) for k, v in timings.items()}
        ans.timings_ms["total_ms"] = round(sum(timings.values()), 1)
        ans.usage = self.client.ledger.summary("generate")
        return ans

    # ------------------------------------------------------------------ #

    def render(self, ans: Answer, show_evidence: bool = True) -> str:
        """Human-readable answer. Citations are shown inline because an answer
        whose citations live in a footnote is an answer nobody checks."""
        if ans.status in ("refused", "error"):
            head = "NO ANSWER" if ans.status == "refused" else "ERROR"
            out = [f"{head}: {ans.refusal_reason}"]
            if ans.dropped_claims:
                out.append(f"\n({len(ans.dropped_claims)} drafted claim(s) failed "
                           f"verification and were withheld)")
            return "\n".join(out)

        lines = []
        for i, c in enumerate(ans.claims, 1):
            src = self.r.get(c.citation.chunk_id)
            loc = src.locator() if src else c.citation.chunk_id
            mark = {"grounded": "✓", "derived": "≈"}.get(c.verdict, "?")
            lines.append(f"{mark} {c.text}")
            lines.append(f"    └─ {loc}  [{c.citation.chunk_id}]")
            if show_evidence:
                lines.append(f'       "{c.citation.quote.strip()[:180]}"')
            if c.derivation_detail:
                d = c.derivation_detail[0]
                lines.append(f"       computed: {d.get('relation')} of "
                             f"{', '.join(d.get('operands', []))}")
        if ans.dropped_claims:
            lines.append(f"\n[{len(ans.dropped_claims)} claim(s) redacted — failed "
                         f"source verification]")
            for c in ans.dropped_claims:
                why = ("quote not found in cited excerpt"
                       if c.verdict == "uncited"
                       else ", ".join(d["raw"] for d in c.ungrounded_detail))
                lines.append(f"    ✗ {c.text[:110]}…  ({why})")
        return "\n".join(lines)
