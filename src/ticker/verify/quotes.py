"""Quote verification.

A citation is a promise: "this text appears in that document." The cheapest way
to break the promise is to cite a real excerpt and then paraphrase it inside the
quote marks — which reads as evidence, survives a skim, and is false.

So the quote is checked against the chunk it cites, character by character after
normalisation. Three outcomes, kept distinct because they mean different things:

    exact   the span is in the chunk
    near    the span is in the chunk modulo whitespace/hyphenation noise from the
            PDF extractor — a tolerance for our own pipeline, not for the model
    absent  the model wrote something the source does not say

`absent` fails the citation, and a claim with a failed citation does not reach
the user regardless of whether its numbers happen to check out.
"""

from __future__ import annotations

import difflib
import re

from ..numerics import normalize_text

NEAR_THRESHOLD = 0.90
MIN_QUOTE_CHARS = 12


def canon(text: str) -> str:
    t = normalize_text(text).casefold()
    t = t.replace("-\n", "").replace("\n", " ")
    t = re.sub(r"[^\w%.,()/&+-]+", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def verify_quote(quote: str, chunk_text: str) -> tuple[str, float]:
    q, c = canon(quote), canon(chunk_text)
    if not q or len(q) < MIN_QUOTE_CHARS:
        return "absent", 0.0
    if q in c:
        return "exact", 1.0

    # Longest common block, as a fraction of the quote. Chunks are ~1.5 kB, so
    # the quadratic matcher is fine and needs no windowing heuristics.
    sm = difflib.SequenceMatcher(None, q, c, autojunk=False)
    match = sm.find_longest_match(0, len(q), 0, len(c))
    covered = match.size / len(q)
    if covered >= NEAR_THRESHOLD:
        return "near", round(covered, 4)

    # Fall back to total overlap: PDF extraction sometimes injects a stray
    # header mid-sentence, splitting one true quote into two long blocks.
    total = sum(b.size for b in sm.get_matching_blocks())
    ratio = total / len(q)
    if ratio >= NEAR_THRESHOLD and match.size / len(q) >= 0.5:
        return "near", round(ratio, 4)
    return "absent", round(max(covered, 0.0), 4)
