"""Financial numeral extraction and matching.

This is the module the rest of the project is really about.

A RAG system over financial documents fails in exactly one way that matters:
it states a number the source does not contain. Detecting that automatically is
harder than it looks, because Indian filings and calls write the same quantity
half a dozen ways:

    ₹1,23,456 crore   Rs. 1.23 lakh crore   INR 1,234.56 bn   $14.8bn
    12.4%             1,240 bps             1.24 percentage points

Naive substring matching flags all of these as hallucinations. So we parse every
numeral into a canonical (value, kind, currency) triple, and compare on value
with a tolerance derived from the *significant figures actually written* — because
"about ₹1.2 lakh crore" genuinely does ground "₹1,23,456 crore", and a verifier
that says otherwise is a verifier nobody will trust.

Three match rules, reported separately so the numbers stay honest:
    exact     — equal within a tight relative tolerance
    rounding  — equal within the half-ulp implied by the written precision
    derived   — not present, but reconstructible by one arithmetic step from
                two numerals that *are* present (YoY growth, margins, deltas)
"""

from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from itertools import permutations

# --------------------------------------------------------------------------- #
# Lexicon
# --------------------------------------------------------------------------- #

SCALES: dict[str, float] = {
    "hundred": 1e2,
    "thousand": 1e3, "k": 1e3,
    "lakh": 1e5, "lac": 1e5, "lakhs": 1e5, "lacs": 1e5,
    "million": 1e6, "millions": 1e6, "mn": 1e6, "mln": 1e6,
    "crore": 1e7, "crores": 1e7, "cr": 1e7, "crs": 1e7,
    "billion": 1e9, "billions": 1e9, "bn": 1e9, "bln": 1e9,
    "trillion": 1e12, "trillions": 1e12, "tn": 1e12, "trn": 1e12,
}

CURRENCIES: dict[str, str] = {
    "₹": "INR", "rs": "INR", "rs.": "INR", "inr": "INR", "rupees": "INR",
    "$": "USD", "us$": "USD", "usd": "USD", "dollars": "USD",
    "€": "EUR", "eur": "EUR", "£": "GBP", "gbp": "GBP",
}

# Longest-first alternations; Python's `|` is leftmost-first, so order matters.
_SCALE_ALT = (
    r"lakhs?|lacs?|crores?|crs?|cr|millions?|mln|mn|billions?|bln|bn|"
    r"trillions?|trn|tn|thousands?|hundred|k(?![a-z])"
)
_CUR_ALT = r"₹|Rs\.?|INR|US\$|USD|\$|€|EUR|£|GBP"
_PCT_ALT = (
    r"percentage\s+points?|per\s?cent(?:age)?|percent|pct|%|"
    r"basis\s+points?|bps|ppt?s?"
)
# Indian (1,23,456) and Western (123,456) grouping, or plain digits.
_NUM_ALT = r"\d{1,3}(?:,\d{2,3})+(?:\.\d+)?|\d+(?:\.\d+)?"

TOKEN_RE = re.compile(
    rf"""
    (?P<open>\()?                                  # accounting negative
    \s*
    (?P<sign>-|minus\s+)?
    \s*
    (?P<cur>{_CUR_ALT})?                           # ₹ / Rs. / $
    \s*
    (?P<num>{_NUM_ALT})
    \s*
    (?P<close1>\))?                                # "(12.3) crore"
    \s*
    (?P<scale1>{_SCALE_ALT})?                      # crore / mn / k
    \s*
    (?P<scale2>{_SCALE_ALT})?                      # "lakh crore"
    \s*
    (?P<pct>{_PCT_ALT})?                           # % / bps / pp
    \s*
    (?P<close>\))?
    """,
    re.IGNORECASE | re.VERBOSE,
)

# Fiscal-period tokens are identifiers, not quantities: matched exactly, never
# rounded, and excluded from the derivation search.
PERIOD_RE = re.compile(
    r"\b(?:(?P<q>[1-4])\s?Q|Q\s?(?P<q2>[1-4]))?[\s-]?"
    # Transcripts write the fiscal year every way imaginable: FY26, FY '25,
    # FY-25, FY 2025, fiscal 2026. Missing the apostrophe form made "FY '25"
    # parse as the bare count 25, which could then never match FY25 anywhere.
    r"(?:FY|CY|fiscal(?:\s+year)?)\s*['\u2019-]?\s*(?P<fy>\d{2,4})\b|"
    r"\b(?P<year>(?:19|20)\d{2})\b|"
    # A bare "Q4" with no year attached. Without this the tokenizer reads the
    # digit as the quantity 4 and then reports it as an ungrounded figure.
    r"\b(?:Q\s?(?P<bq>[1-4])|(?P<bq2>[1-4])\s?Q)\b",
    re.IGNORECASE,
)

# "0.41:1" is a single ratio, not the two counts 0.41 and 1. Reading the ":1" as
# an independent figure produced an ungrounded numeral on every debt-to-equity
# claim ever written.
RATIO_RE = re.compile(
    r"(?<![\d.])(?P<a>\d+(?:\.\d+)?)\s*:\s*(?P<b>\d+(?:\.\d+)?)(?!\d)(?!\.\d)")

PP_RE = re.compile(r"percentage\s+points?|^ppt?s?$", re.IGNORECASE)
BPS_RE = re.compile(r"basis\s+points?|bps", re.IGNORECASE)


# --------------------------------------------------------------------------- #
# Numeral
# --------------------------------------------------------------------------- #

@dataclass(frozen=True)
class Numeral:
    raw: str
    start: int
    end: int
    value: float          # canonical magnitude (base currency units, or percent)
    kind: str             # currency | percent | pp | count | period
    currency: str | None = None
    scale_mult: float = 1.0
    mantissa: str = ""    # digits as written, drives the rounding tolerance

    @property
    def signed(self) -> float:
        return self.value

    @property
    def magnitude(self) -> float:
        return abs(self.value)

    def __str__(self) -> str:  # pragma: no cover - debug aid
        return f"{self.raw!r}→{self.value:g}[{self.kind}]"


def _to_float(num: str) -> tuple[float, str]:
    """'1,23,456.78' -> (123456.78, '123456.78'). Handles both grouping systems."""
    clean = num.replace(",", "").strip()
    return float(clean), clean


def _ulp(mantissa: str, scale_mult: float, trailing_zero_rounding: bool) -> float:
    """The unit in the last place of the number *as written*, in canonical units.

    This, not a percentage of the magnitude, is the right basis for tolerance.
    A relative rule is catastrophically loose at scale: 0.1% of Rs. 1,23,456
    crore is Rs. 123 crore, so a model could invent a figure Rs. 100 crore away
    from the source and be scored as grounded. The precision the author chose to
    write is the precision at which the number has to agree.

    '1.2'   -> 0.1
    '1234'  -> 1
    '15000' -> 1000, but only under trailing_zero_rounding (i.e. read as "about")
    """
    if "." in mantissa:
        decimals = len(mantissa.split(".", 1)[1])
        ulp = 10.0 ** (-decimals)
    else:
        digits = mantissa.lstrip("0") or "0"
        trailing = len(digits) - len(digits.rstrip("0"))
        if trailing and trailing_zero_rounding:
            ulp = 10.0 ** min(trailing, 4)
        else:
            ulp = 1.0
    return ulp * scale_mult


# --------------------------------------------------------------------------- #
# Extraction
# --------------------------------------------------------------------------- #

def normalize_text(text: str) -> str:
    """NFKC + fold typographic punctuation. Applied before any matching."""
    t = unicodedata.normalize("NFKC", text)
    for a, b in (("\u2018", "'"), ("\u2019", "'"), ("\u201c", '"'), ("\u201d", '"'),
                 ("\u2013", "-"), ("\u2014", "-"), ("\u2212", "-"), ("\u00a0", " ")):
        t = t.replace(a, b)
    return t


def _period_spans(text: str) -> list[tuple[int, int, float]]:
    out = []
    for m in PERIOD_RE.finditer(text):
        if m.group("year"):
            out.append((m.start(), m.end(), float(m.group("year"))))
        elif m.group("bq") or m.group("bq2"):
            out.append((m.start(), m.end(),
                        int(m.group("bq") or m.group("bq2")) / 10.0))
            continue
        else:
            raw = m.group("fy")
            if raw is None:
                continue
            yr = int(raw)
            yr = 2000 + yr if yr < 100 else yr
            q = m.group("q") or m.group("q2")
            val = yr + (int(q) / 10.0 if q else 0.0)
            out.append((m.start(), m.end(), val))
    return out


def extract(text: str) -> list[Numeral]:
    """Every numeral in `text`, canonicalised. Periods are tagged, not dropped."""
    text = normalize_text(text)
    periods = _period_spans(text)
    period_cover = {(s, e) for s, e, _ in periods}
    out: list[Numeral] = []

    for s, e, val in periods:
        out.append(Numeral(raw=text[s:e], start=s, end=e, value=val,
                           kind="period", mantissa=str(int(val))))

    for m in RATIO_RE.finditer(text):
        a, b = float(m.group("a")), float(m.group("b"))
        if b == 0:
            continue
        period_cover.add((m.start(), m.end()))
        out.append(Numeral(raw=m.group(0), start=m.start(), end=m.end(),
                           value=a / b, kind="ratio", mantissa=m.group("a")))

    for m in TOKEN_RE.finditer(text):
        num = m.group("num")
        if num is None:
            continue
        ns, ne = m.start("num"), m.end("num")
        # Skip numerals already consumed as a fiscal period.
        if any(ps <= ns and ne <= pe for ps, pe in period_cover):
            continue

        value, mantissa = _to_float(num)
        scale_mult = 1.0
        for g in ("scale1", "scale2"):
            tok = m.group(g)
            if tok:
                scale_mult *= SCALES.get(tok.lower().rstrip("."), 1.0)

        pct = m.group("pct")
        cur = m.group("cur")
        kind, currency = "count", None
        if pct:
            if BPS_RE.search(pct):
                kind, value = "percent", value / 100.0
                mantissa = f"{value:.10g}"
            elif PP_RE.search(pct):
                kind = "pp"
            else:
                kind = "percent"
        elif cur:
            kind = "currency"
            currency = CURRENCIES.get(cur.lower().rstrip("."), cur.upper())

        value *= scale_mult
        closed = m.group("close") or m.group("close1")
        negative = bool(m.group("sign")) or bool(m.group("open") and closed)
        if negative:
            value = -value

        out.append(Numeral(
            raw=text[m.start():m.end()].strip(), start=m.start(), end=m.end(),
            value=value, kind=kind, currency=currency,
            scale_mult=scale_mult, mantissa=mantissa,
        ))

    out.sort(key=lambda n: (n.start, n.end))
    return out


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #

@dataclass
class MatchResult:
    matched: bool
    rule: str = "none"                  # exact | rounding | none
    source: Numeral | None = None
    delta: float = 0.0
    note: str = ""


def kinds_compatible(a: Numeral, b: Numeral, strict_currency: bool = False) -> bool:
    """`count` bridges to `currency`: tables put the ₹ in the column header, not
    the cell, so refusing that match would manufacture false hallucinations."""
    if a.kind == b.kind:
        if a.kind == "currency" and strict_currency and a.currency != b.currency:
            return False
        return True
    # A table cell carries its unit in the column header, not in the cell. The
    # currency case was the obvious one ("68,120" under "(Rs. crore)"); the
    # percentage case is identical and just as common in Indian ratio tables —
    # "Cost to income | 47.00" under a "%" header, "NIM | 4.60". Refusing to
    # bridge these marks correct, table-derived answers as fabricated.
    #
    # Matches made this way are tagged `unit_inferred` in the detail, so the
    # report never conflates them with a figure written out in full.
    bridge = {"count", "currency"}
    if {a.kind, b.kind} <= bridge:
        return True
    if {a.kind, b.kind} == {"percent", "pp"}:
        return True
    if {a.kind, b.kind} <= {"count", "percent", "pp"}:
        return True
    if {a.kind, b.kind} <= {"ratio", "count"}:
        return True
    return False


def _variants(cand: Numeral, source_scale: float) -> list[tuple[float, str]]:
    """A table cell reads its unit off the column header.

    "| Specialty | 68,120 |" under a header of "(Rs. crore)" means Rs. 68,120
    crore, and a verifier that only sees 68,120 will flag every table-derived
    figure in the answer as a hallucination. The document's reporting scale comes
    from the manifest, so the bare cell is also tested at that scale — and the
    match is labelled `implied_scale` so the report never conflates it with a
    figure that was actually written out in full.
    """
    out = [(cand.magnitude, "")]
    if source_scale > 1.0 and cand.scale_mult == 1.0 and cand.kind in ("count", "currency"):
        out.append((cand.magnitude * source_scale, "implied_scale"))
    return out


def match_numeral(
    target: Numeral,
    pool: list[Numeral],
    rel_tol: float = 1e-6,
    trailing_zero_rounding: bool = True,
    strict_currency: bool = False,
    source_scale: float = 1.0,
) -> MatchResult:
    """Is `target` present in `pool`? Tightest rule that fires wins.

    exact     agrees at the *finer* of the two written precisions — the two
              numbers are the same number, allowing only float noise
    rounding   agrees at the *coarser* precision — one author wrote fewer
              significant figures, so "about Rs. 1.2 lakh crore" grounds
              "Rs. 1,23,456 crore" but "Rs. 1,23,459 crore" does not
    """
    best = MatchResult(matched=False)
    tgt = target.magnitude

    for cand in pool:
        if not kinds_compatible(target, cand, strict_currency):
            continue

        if target.kind == "period" or cand.kind == "period":
            # A period is an identifier, not a quantity. "Q4 FY26" and "FY26"
            # designate the same fiscal year at different granularity, and a
            # source that says "FY26" does support a claim about Q4 FY26 — it is
            # the quarter that is unstated, not contradicted.
            ty, cy = int(tgt), int(cand.magnitude)
            tq = round((tgt - ty) * 10)
            cq = round((cand.magnitude - cy) * 10)
            if ty == 0 or cy == 0:          # bare "Q4": compare the quarter only
                if tq == cq or tq == 0 or cq == 0:
                    return MatchResult(True, "exact", cand, 0.0)
                continue
            if ty == cy and (tq == 0 or cq == 0 or tq == cq):
                return MatchResult(True, "exact", cand, 0.0)
            continue

        sign_note = "sign differs" if (target.value < 0) != (cand.value < 0) else ""
        if target.kind != cand.kind and {target.kind, cand.kind} <= {
                "count", "percent", "pp"}:
            sign_note = (sign_note + " unit_inferred").strip()

        for src, extra in _variants(cand, source_scale):
            delta = abs(tgt - src)
            note = " ".join(x for x in (sign_note, extra) if x)
            mult = cand.scale_mult * (source_scale if extra else 1.0)

            fine = min(_ulp(target.mantissa, target.scale_mult, False),
                       _ulp(cand.mantissa, mult, False))
            if delta <= max(0.5 * fine, rel_tol * max(tgt, src), 1e-9):
                return MatchResult(True, "exact", cand, delta, note)

            coarse = max(_ulp(target.mantissa, target.scale_mult, trailing_zero_rounding),
                         _ulp(cand.mantissa, mult, trailing_zero_rounding))
            if delta <= 0.5 * coarse and not best.matched:
                best = MatchResult(True, "rounding", cand, delta, note)

    return best


# --------------------------------------------------------------------------- #
# Derivations
# --------------------------------------------------------------------------- #

@dataclass
class Derivation:
    found: bool
    relation: str = ""
    operands: tuple[str, str] = ("", "")
    computed: float = 0.0
    delta: float = 0.0


def _relations(a: Numeral, b: Numeral):
    """Arithmetic an analyst legitimately does in one step."""
    av, bv = a.value, b.value
    yield "difference", av - bv
    yield "sum", av + bv
    if abs(bv) > 1e-12:
        yield "growth_pct", (av / bv - 1.0) * 100.0
        yield "ratio_pct", (av / bv) * 100.0
        yield "ratio", av / bv


def check_derivation(
    target: Numeral,
    pool: list[Numeral],
    rel_tol: float = 1e-4,
    max_operands: int = 12,
    source_scale: float = 1.0,
) -> Derivation:
    """Can `target` be reconstructed in one arithmetic step from the source?

    Written because the first version of this verifier flagged every YoY growth
    figure as a hallucination. Margins, deltas and growth rates are *computed*
    from quoted numbers, not quoted themselves; calling that a hallucination is
    the verifier being wrong, not the model.

    The tolerance is precision-based for the same reason matching is. A relative
    tolerance here is worse than useless: with a dozen numerals in a chunk there
    are ~130 candidate pairs and five relations each, so a loose band will find
    *something* that lands near almost any figure. That is how a verifier starts
    certifying hallucinations as arithmetic. Tight band, and trivial relations
    that reproduce an operand are rejected outright.
    """
    quantities = [n for n in pool if n.kind in ("currency", "count", "percent", "pp")]

    # Order the candidates by whether they *can* produce this target before
    # truncating to `max_operands`.
    #
    # The cap exists for a good reason — a wide pool makes some pair land near
    # almost any figure, which is how a verifier starts certifying hallucinations
    # as arithmetic. But taking the first N in document order throws away the
    # only operands that could have worked. A percentage-point delta can only
    # come from two percentages (enforced below), and in a chunk that opens with
    # twenty currency figures every percentage falls outside the window. So
    # "NIM moderated to 4.60% from 4.96%, a decline of 36 basis points" was
    # reported ungrounded while 4.96 - 4.60 = 0.36 sat in the pool, unexamined.
    #
    # Sorting first is strictly safer than raising the cap: the same number of
    # pairs are tried, just the ones that could plausibly be the derivation.
    if target.kind in ("percent", "pp"):
        _rank = {"percent": 0, "pp": 0, "currency": 1, "count": 1}
    else:
        _rank = {"currency": 0, "count": 0, "percent": 1, "pp": 1}
    quantities.sort(key=lambda n: _rank.get(n.kind, 2))   # stable: keeps doc order
    quantities = quantities[:max_operands]
    if source_scale > 1.0:
        quantities = quantities + [
            Numeral(n.raw, n.start, n.end, n.value * source_scale, n.kind,
                    n.currency, n.scale_mult * source_scale, n.mantissa)
            for n in quantities
            if n.scale_mult == 1.0 and n.kind in ("count", "currency")]
    tgt = target.magnitude
    tol = max(0.5 * _ulp(target.mantissa, target.scale_mult, True),
              rel_tol * tgt, 1e-9)

    for a, b in permutations(quantities, 2):
        if target.kind in ("percent", "pp"):
            allowed = {"growth_pct", "ratio_pct", "difference"}
        elif target.kind in ("currency", "count"):
            allowed = {"difference", "sum", "ratio"}
        else:
            allowed = set()
        for rel, val in _relations(a, b):
            if rel not in allowed or not math.isfinite(val):
                continue
            if rel == "difference" and target.kind in ("percent", "pp"):
                if a.kind not in ("percent", "pp") or b.kind not in ("percent", "pp"):
                    continue
            # A "derivation" that just reproduces one of its own operands is not
            # a derivation; direct matching would already have caught it.
            if any(abs(abs(val) - o.magnitude) <= tol for o in (a, b)):
                continue
            delta = abs(abs(val) - tgt)
            if delta <= tol:
                return Derivation(True, rel, (a.raw, b.raw), val, delta)
    return Derivation(False)


# --------------------------------------------------------------------------- #
# Convenience
# --------------------------------------------------------------------------- #

def summarise(nums: list[Numeral]) -> str:  # pragma: no cover - debug aid
    return ", ".join(f"{n.raw}→{n.value:,.4g}({n.kind})" for n in nums)
