"""Number grounding at claim level.

For every numeral in a claim, ask in order:

1. Is it *in* the excerpt the claim cites?                      -> quoted
2. Can it be computed in one step from numerals in that excerpt? -> derived (cited)
3. Is it in another excerpt this same answer cites?              -> quoted (cross)
4. Can it be computed from numerals across those excerpts?       -> derived (cross)
5. Otherwise                                                     -> ungrounded

The ordering is the whole design. Checking only step 1 marks every YoY growth
figure a hallucination and yields a metric so pessimistic nobody acts on it.
Checking steps 1-4 as one undifferentiated bucket yields a metric so generous it
means nothing. Keeping them separate means the headline rate is defensible and
the breakdown answers the follow-up question before it is asked.

Cross-excerpt grounding is reported apart from cited-excerpt grounding because it
is genuinely weaker evidence: the figure is somewhere in what the system read,
but not where the system said it was.
"""

from __future__ import annotations

from dataclasses import dataclass

from ..models import Claim
from ..numerics import (SCALES, Numeral, check_derivation, extract,
                        match_numeral)


def scale_multiplier(reporting_scale: str) -> float:
    """'crore' -> 1e7. Unknown or absent -> 1.0 (no implied scaling)."""
    return SCALES.get((reporting_scale or "").strip().lower(), 1.0)

IGNORE_KINDS: set[str] = set()          # periods are checked too; they get faked


@dataclass
class NumberVerdict:
    total: int = 0                       # quantities only; periods counted apart
    periods: int = 0
    periods_unmatched: int = 0
    quoted: int = 0
    quoted_cross: int = 0
    derived: int = 0
    derived_cross: int = 0
    ungrounded: int = 0
    rounding_matches: int = 0
    details: list[dict] = None

    def __post_init__(self):
        if self.details is None:
            self.details = []

    @property
    def grounded(self) -> int:
        return self.quoted + self.quoted_cross + self.derived + self.derived_cross

    @property
    def ungrounded_rate(self) -> float:
        return (self.ungrounded / self.total) if self.total else 0.0


def verify_numbers(claim_text: str, cited_text: str,
                   other_texts: list[str] | None = None,
                   rel_tol: float = 1e-6,
                   trailing_zero_rounding: bool = True,
                   source_scale: float = 1.0) -> NumberVerdict:
    # Periods are separated out and never block the gate.
    #
    # They were treated as ordinary numerals, and it wrecked the results: a claim
    # reading "12.4% volume growth in Q4 FY26" was marked ungrounded because the
    # source said "during the quarter" rather than naming the period. The figure
    # matched perfectly; the label did not. Transcripts write periods a dozen ways
    # ("Q4", "the quarter", "FY '25", "March quarter"), so requiring a lexical
    # match manufactures false hallucinations at a rate that swamps the real ones.
    #
    # They are still checked and still reported — a period that contradicts the
    # source is worth surfacing — but as a warning, not a redaction.
    all_nums = extract(claim_text)
    nums = [n for n in all_nums if n.kind != "period"]
    claim_periods = [n for n in all_nums if n.kind == "period"]
    primary = extract(cited_text)
    secondary: list[Numeral] = []
    for t in (other_texts or []):
        secondary.extend(extract(t))

    v = NumberVerdict(total=len(nums), periods=len(claim_periods))

    pool_periods = [p for p in primary if p.kind == "period"] + \
        [p for t in (other_texts or []) for p in extract(t) if p.kind == "period"]
    for per in claim_periods:
        hit = match_numeral(per, pool_periods)
        v.details.append({"raw": per.raw, "value": per.value, "kind": "period",
                          "status": "period_matched" if hit.matched
                          else "period_unstated", "scope": "cited"})
        if not hit.matched:
            v.periods_unmatched += 1

    for n in nums:
        rec: dict = {"raw": n.raw, "value": n.value, "kind": n.kind}

        m = match_numeral(n, primary, rel_tol=rel_tol,
                          trailing_zero_rounding=trailing_zero_rounding,
                          source_scale=source_scale)
        if m.matched:
            v.quoted += 1
            v.rounding_matches += (m.rule == "rounding")
            rec.update(status="quoted", scope="cited", rule=m.rule,
                       source=m.source.raw if m.source else "", note=m.note)
            v.details.append(rec)
            continue

        d = check_derivation(n, primary, source_scale=source_scale)
        if d.found:
            v.derived += 1
            rec.update(status="derived", scope="cited", relation=d.relation,
                       operands=list(d.operands), computed=round(d.computed, 6))
            v.details.append(rec)
            continue

        if secondary:
            m2 = match_numeral(n, secondary, rel_tol=rel_tol,
                               trailing_zero_rounding=trailing_zero_rounding,
                               source_scale=source_scale)
            if m2.matched:
                v.quoted_cross += 1
                v.rounding_matches += (m2.rule == "rounding")
                rec.update(status="quoted", scope="cross", rule=m2.rule,
                           source=m2.source.raw if m2.source else "", note=m2.note)
                v.details.append(rec)
                continue
            d2 = check_derivation(n, primary + secondary, source_scale=source_scale)
            if d2.found:
                v.derived_cross += 1
                rec.update(status="derived", scope="cross", relation=d2.relation,
                           operands=list(d2.operands), computed=round(d2.computed, 6))
                v.details.append(rec)
                continue

        v.ungrounded += 1
        rec.update(status="ungrounded", scope="none")
        v.details.append(rec)

    return v


def apply_to_claim(claim: Claim, cited_text: str,
                   other_texts: list[str] | None = None, **kw) -> NumberVerdict:
    """Run verification and write the outcome onto the claim.

    Verdict precedence: a broken citation dominates. A claim whose quote is not
    in the source is `uncited` even if every number in it happens to be right —
    the evidence chain is what failed, and that is the thing being sold.
    """
    v = verify_numbers(claim.text, cited_text, other_texts, **kw)
    claim.numerals_total = v.total
    claim.numerals_quoted = v.quoted + v.quoted_cross
    claim.numerals_derived = v.derived + v.derived_cross
    claim.numerals_ungrounded = v.ungrounded
    claim.periods_unmatched = v.periods_unmatched
    claim.ungrounded_detail = [d for d in v.details if d["status"] == "ungrounded"]
    claim.derivation_detail = [d for d in v.details if d["status"] == "derived"]

    if claim.citation.quote_status == "absent":
        claim.verdict = "uncited"
    elif v.ungrounded > 0:
        claim.verdict = "ungrounded"
    elif claim.numerals_derived > 0:
        claim.verdict = "derived"
    else:
        claim.verdict = "grounded"
    return v
