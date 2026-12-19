"""The gate: verification in the serving path, not only in the report.

This is the design decision the project stands on. Most RAG systems measure
hallucination offline and ship the raw model output anyway; the eval is a report
card, and the user still gets the wrong number. Here the verifier runs on every
answer before it is returned, and a claim that fails cannot be displayed.

That has a cost, and the cost is the honest part. Dropping unverifiable claims
lowers hallucination *and* lowers coverage — sometimes the model was right and
the verifier could not confirm it. So both are measured and reported together:
`redact` is a precision/recall trade-off, not a free win, and the report shows
the whole curve rather than the flattering end of it.

Policies:
    strict    any failing claim voids the answer -> refusal
    redact    failing claims are removed; the rest is returned, marked  (default)
    annotate  nothing is removed; failures are flagged  (use for eval baselines)
"""

from __future__ import annotations

from ..models import Answer, Claim

POLICIES = ("strict", "redact", "annotate")


def _failed(c: Claim) -> bool:
    return c.verdict in ("ungrounded", "uncited")


def apply_gate(answer: Answer, policy: str = "redact") -> Answer:
    if policy not in POLICIES:
        raise ValueError(f"unknown gate policy: {policy}")
    answer.gate_policy = policy

    if answer.status == "refused":
        return answer

    failing = [c for c in answer.claims if _failed(c)]

    if policy == "annotate":
        answer.status = "answered" if answer.claims else "refused"
        if failing:
            answer.notes.append(
                f"{len(failing)} of {len(answer.claims)} claims failed verification "
                f"(not removed: policy=annotate)")
        return answer

    if policy == "strict" and failing:
        answer.dropped_claims = list(answer.claims)
        answer.claims = []
        answer.status = "refused"
        answer.refusal_reason = (
            "The drafted answer contained a figure or quotation that could not be "
            "verified against the cited source, so it was withheld.")
        answer.notes.append(f"strict gate voided {len(failing)} failing claim(s)")
        return answer

    kept = [c for c in answer.claims if not _failed(c)]
    answer.dropped_claims = failing
    answer.claims = kept
    if not kept:
        answer.status = "refused"
        answer.refusal_reason = (
            "Every drafted claim failed source verification, so nothing was returned.")
    elif failing:
        answer.status = "partial"
        answer.notes.append(
            f"redacted {len(failing)} unverifiable claim(s); "
            f"{len(kept)} verified claim(s) returned")
    else:
        answer.status = "answered"
    return answer


def verification_stats(answers: list[Answer]) -> dict:
    """Corpus-level counters. Pre-gate numbers include dropped claims, because
    the pre/post comparison is the result — reporting only post-gate would be
    scoring the system on the evidence it deleted."""
    all_claims = [c for a in answers for c in a.claims + a.dropped_claims]
    kept = [c for a in answers for c in a.claims]
    nums_all = sum(c.numerals_total for c in all_claims)
    nums_bad = sum(c.numerals_ungrounded for c in all_claims)
    nums_kept = sum(c.numerals_total for c in kept)
    nums_kept_bad = sum(c.numerals_ungrounded for c in kept)

    def rate(a: int, b: int) -> float:
        return round(a / b, 4) if b else 0.0

    return {
        "answers": len(answers),
        "claims_drafted": len(all_claims),
        "claims_returned": len(kept),
        "claims_redacted": len(all_claims) - len(kept),
        "claim_retention": rate(len(kept), len(all_claims)),
        "numerals_drafted": nums_all,
        "numerals_returned": nums_kept,
        "ungrounded_rate_pre_gate": rate(nums_bad, nums_all),
        "ungrounded_rate_post_gate": rate(nums_kept_bad, nums_kept),
        "uncited_claims": sum(1 for c in all_claims if c.verdict == "uncited"),
        "derived_numerals": sum(c.numerals_derived for c in all_claims),
        "periods_unstated": sum(getattr(c, "periods_unmatched", 0) for c in all_claims),
        "answers_refused": sum(1 for a in answers if a.status == "refused"),
        "answers_partial": sum(1 for a in answers if a.status == "partial"),
    }
