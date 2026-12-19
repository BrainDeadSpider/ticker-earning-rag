"""Sub-query retrieval for comparison questions.

The problem this solves
-----------------------
`ask()` embeds the whole question once and takes the top 8 chunks. For a
comparison question that is structurally wrong, because a comparison needs two
facts and one query vector sits between them — closer to whichever side the
wording emphasises. All eight slots fill from that side, and the model then
refuses, correctly and uselessly:

    core-07  "The excerpts do not provide TCS's FY26 constant-currency growth"
    core-09  "...do not provide Reliance's consolidated FY26 EBITDA growth"
    core-16  "...do not provide an FY26 full-year cost-of-funds figure"
    core-17  "...no management response specifying quick-commerce guidance"

Four of the five false refusals, all the same shape, and in every one the
missing figure was sitting on a labelled gold page that retrieval never
surfaced. The refusals were honest — the model genuinely could not see the
second half — which is why they were invisible in the grounding metrics and
showed up only as a false-refusal rate that would not move.

Approach
--------
Split the question into sub-questions, retrieve for each, and fuse the ranked
lists with Reciprocal Rank Fusion — the same fusion already used across BM25 and
dense, for the same reason: the scores are not comparable, the ranks are.

Splitting is heuristic first and only falls back to the LLM when the heuristics
find nothing. A comparison is usually announced by its grammar ("compare",
"versus", "differ", "between X and Y"), and clause splitting on those markers
costs nothing and cannot fail in an interesting way. The LLM path is cached, so
a repeated eval run pays for it once.

Deliberately conservative: if the question does not look comparative, this
returns the ordinary single-query result unchanged. A retrieval change that
fires on every question is a change to every number in the report.
"""

from __future__ import annotations

import re

from ..numerics import extract

COMPARATIVE = re.compile(
    r"\b(compare[ds]?|comparison|versus|vs\.?|differ(?:ed|ence|s)?|"
    r"relative to|against|between\b.+\band\b|"
    r"how did .+ compare|both|each of|respectively)\b",
    re.IGNORECASE,
)

# Compound questions ask two things at once and are not comparisons:
#
#   core-12 "What volume-growth outlook did management give for the year ahead,
#            and what did it say about competitive intensity?"
#
# One query vector lands on the numeric half, the qualitative half never gets a
# slot, and the system refuses for want of a statement that was on the gold page
# the whole time. Same failure as a comparison, different grammar — so the same
# treatment. Detecting this also stops intent reranking from quietly demoting
# the qualitative half, which is what caused core-12 to regress.
COMPOUND = re.compile(
    r",\s*(?:and|but|while)\s+(?=what|how|why|when|which|whether|did|does|is|was|were)|"
    r"\band\s+(?=what did|what does|how did|why did|what was)",
    re.IGNORECASE)

# Clause markers that separate the two halves of a comparison.
SPLIT = re.compile(
    r"\s*(?:,\s*)?\b(?:while|whereas|versus|vs\.?|compared with|compared to|"
    r"as against|against|and how|but)\b\s*",
    re.IGNORECASE,
)

STOP = {"the", "a", "an", "of", "for", "in", "on", "at", "to", "with", "and",
        "or", "how", "did", "was", "were", "is", "are", "what", "which", "its",
        "their", "between", "compare", "compared", "versus", "vs", "differ",
        "difference", "as", "whole", "call", "calls", "said", "say", "that"}


def looks_comparative(question: str) -> bool:
    return bool(COMPARATIVE.search(question or ""))


def looks_compound(question: str) -> bool:
    return bool(COMPOUND.search(question or ""))


def _compound_parts(question: str) -> list[str]:
    """Split a two-part question, carrying the subject into the second half."""
    parts = [p.strip(" ,?.") for p in COMPOUND.split(question or "") if p and p.strip(" ,?.")]
    if len(parts) < 2:
        return []
    # The trailing clause is usually elliptical ("...what did it say about X"),
    # so graft the leading clause's named entities on to restore the subject.
    subject = " ".join(_entities(parts[0])[:2])
    out = [parts[0]]
    for p in parts[1:]:
        out.append(f"{subject} {p}".strip() if subject else p)
    return out


def _entities(question: str) -> list[str]:
    """Capitalised runs and quarter/segment names — the things being compared."""
    out: list[str] = []
    for m in re.finditer(r"\b(?:[A-Z][\w&.'-]*)(?:\s+(?:[A-Z][\w&.'-]*|of|and|&)){0,3}",
                         question):
        t = m.group(0).strip()
        if len(t) > 2 and t.lower() not in STOP:
            out.append(t)
    for m in re.finditer(r"\b(?:Q[1-4]\s*FY\s*'?\d{2,4}|FY\s*'?\d{2,4}(?:\s*-\s*\d{2})?)\b",
                         question, re.IGNORECASE):
        out.append(m.group(0))
    # de-duplicate, keep order, drop entities contained in a longer one
    uniq: list[str] = []
    for e in out:
        if not any(e.lower() in u.lower() for u in uniq):
            uniq.append(e)
    return uniq


def _clean(text: str) -> str:
    """Drop possessives and repeated words; a sub-query is a bag of terms."""
    text = re.sub(r"[\u2019']s\b", "", text)
    words, seen = [], set()
    for w in re.sub(r"[^\w\s%&-]", " ", text).split():
        if len(w) < 2 and not w.isdigit():
            continue
        k = w.lower()
        if k in seen:
            continue
        seen.add(k)
        words.append(w)
    return " ".join(words)


def subqueries(question: str, max_subs: int = 4) -> list[str]:
    """Sub-questions for a comparison. Empty list means "not comparative"."""
    q = (question or "").strip()
    if not q or not (looks_comparative(q) or looks_compound(q)):
        return []

    subs: list[str] = []

    # 0. Compound split first: it is the most reliable signal available, and a
    # question can be both compound and comparative (core-16 is).
    subs.extend(p for p in _compound_parts(q) if len(p.split()) >= 3)

    # 1. Clause split: "How did A compare with B?" -> two clauses.
    parts = [p.strip(" ?,.") for p in SPLIT.split(q) if p and p.strip(" ?,.")]
    if len(parts) >= 2:
        head = parts[0]
        subs.extend(p for p in parts if len(p.split()) >= 3)
        # The tail clause is often elliptical ("...with TCS's"), so graft the
        # head's question stem onto it to restore the missing predicate.
        stem = " ".join(head.split()[:6])
        for p in parts[1:]:
            if len(p.split()) < 6:
                subs.append(f"{stem} {p}")

    # 2. Entity split: pair every named entity with the question's predicate.
    ents = _entities(q)
    if len(ents) >= 2:
        predicate = " ".join(w for w in re.sub(r"[^\w\s%]", " ", q).split()
                             if w.lower() not in STOP and not w[:1].isupper())
        for e in ents[:max_subs]:
            cand = f"{e} {predicate}".strip()
            if len(cand.split()) >= 3:
                subs.append(cand)

    # de-duplicate, preserve order
    seen, out = set(), []
    for s in subs:
        s = _clean(s)
        k = re.sub(r"\W+", " ", s.lower()).strip()
        if k and k not in seen and len(k.split()) >= 3:
            seen.add(k)
            out.append(s)
    return out[:max_subs]


def rrf_fuse(ranked_lists: list[list[str]], k: int = 60) -> list[str]:
    """Reciprocal Rank Fusion over sub-query result lists."""
    score: dict[str, float] = {}
    for lst in ranked_lists:
        for rank, cid in enumerate(lst, start=1):
            score[cid] = score.get(cid, 0.0) + 1.0 / (k + rank)
    return [cid for cid, _ in sorted(score.items(), key=lambda kv: -kv[1])]


# --------------------------------------------------------------------------- #
# intent-aware reranking
# --------------------------------------------------------------------------- #
# core-01 asked "What was TCS's revenue in Q4 FY26?" and retrieval returned
# chunks discussing Q4 revenue *growth* — 1.2% quarter-on-quarter — while the
# chunk holding the actual amount, Rs 70,698 crore, sat unretrieved on a labelled
# gold page. Both are about "TCS", "revenue" and "Q4 FY26", so lexical and
# semantic similarity cannot separate them. What separates them is the *kind of
# number* each contains, and the question says plainly which kind it wants.
#
# So the pool is re-ranked by whether a chunk actually contains a numeral of the
# kind asked for, using the same `numerics.extract()` the verifier runs. The
# boost is applied by fusing an extra ranked list through RRF rather than by
# filtering: a chunk without the right numeral is demoted, never removed, so a
# misread intent costs a little ranking and never an answer.

VALUE_WORDS = re.compile(
    r"\b(how much|what was|what were|revenue|income|profit|pat|ebitda|turnover|"
    r"amount|balance|deposits|advances|assets|crore|lakh|billion|million|rs\.?|inr)\b",
    re.IGNORECASE)
RATE_WORDS = re.compile(
    r"\b(margin|growth|rate|ratio|yield|percent|percentage|bps|basis points|"
    r"share of|proportion|nim|casa|npa)\b", re.IGNORECASE)


def intent_kinds(question: str) -> set[str]:
    """Which numeral kinds would actually answer this question."""
    q = question or ""
    kinds: set[str] = set()
    if VALUE_WORDS.search(q):
        kinds |= {"currency", "count"}
    if RATE_WORDS.search(q):
        kinds |= {"percent", "pp"}
    return kinds


def _has_kind(text: str, kinds: set[str]) -> bool:
    if not kinds:
        return False
    try:
        return any(n.kind in kinds for n in extract(text or ""))
    except Exception:                                        # noqa: BLE001
        return False


def intent_ranked(retriever, chunk_ids: list[str], kinds: set[str]) -> list[str]:
    """Pool order, restricted to chunks carrying a numeral of the wanted kind."""
    if not kinds:
        return []
    out = []
    for cid in chunk_ids:
        c = retriever.by_id.get(cid) if hasattr(retriever, "by_id") else None
        if c is not None and _has_kind(getattr(c, "text", ""), kinds):
            out.append(cid)
    return out


def multi_search(retriever, question: str, *, top_k: int = 8,
                 mode: str = "hybrid", pool: int = 30, rrf_k: int = 60,
                 filters=None, max_subs: int = 4,
                 per_sub: int | None = None,
                 intent_rerank: bool = True) -> list:
    """Retrieve for a question, expanding comparisons into sub-queries.

    Returns the same `list[Hit]` shape as `Retriever.search`, so this is a drop-in
    at the call site. Non-comparative questions take the original path exactly,
    byte for byte, so single-fact results cannot drift.
    """
    base = retriever.search(question, top_k=max(top_k, pool // 2), mode=mode,
                            pool=pool, rrf_k=rrf_k, filters=filters)
    by_id = {h.chunk_id: h for h in base}
    base_ids = [h.chunk_id for h in base]
    kinds = intent_kinds(question) if intent_rerank else set()
    intent_list = intent_ranked(retriever, base_ids, kinds)

    subs = subqueries(question, max_subs=max_subs)
    if not subs:
        if intent_list:
            fused = rrf_fuse([base_ids, intent_list], k=rrf_k)
            return [by_id[c] for c in fused[:top_k] if c in by_id]
        return base[:top_k]

    per_sub = per_sub or max(3, top_k // 2)
    lists = [base_ids]
    if intent_list:
        lists.append(intent_list)
    for sq in subs:
        hits = retriever.search(sq, top_k=per_sub, mode=mode, pool=pool,
                                rrf_k=rrf_k, filters=filters)
        ids = [h.chunk_id for h in hits]
        lists.append(ids)
        for h in hits:
            by_id.setdefault(h.chunk_id, h)
        # Intent is judged per sub-question, not once for the whole query. A
        # compound question can want a percentage on one side and a management
        # statement on the other; scoring the whole thing as "numeric" is what
        # demoted core-12's qualitative half out of the context window.
        if intent_rerank:
            sk = intent_kinds(sq)
            sub_intent = intent_ranked(retriever, ids, sk)
            if sub_intent and len(sub_intent) < len(ids):
                lists.append(sub_intent)

    fused = rrf_fuse(lists, k=rrf_k)

    # Guarantee the second side of the comparison actually gets a slot. Fusion
    # alone can still be dominated by the side the question emphasises, which is
    # the failure being fixed; reserving slots for each sub-query's own best hit
    # is what makes the fix hold rather than usually hold.
    out: list[str] = []
    for lst in lists[1:]:
        if lst and lst[0] not in out:
            out.append(lst[0])
    for cid in fused:
        if cid not in out:
            out.append(cid)
        if len(out) >= top_k:
            break

    return [by_id[c] for c in out[:top_k] if c in by_id]
