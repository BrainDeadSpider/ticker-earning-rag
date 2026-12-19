"""The verifier's own tests.

A verification component that is not itself tested is a claim, not a control.
These tests are the evidence that the number-grounding check catches what the
README says it catches — including the cases that broke earlier versions of it.
"""

import pytest

from ticker.numerics import (check_derivation, extract, match_numeral,
                             normalize_text)


def one(text):
    nums = [n for n in extract(text) if n.kind != "period"]
    assert nums, f"nothing extracted from {text!r}"
    return nums[0]


# --------------------------------------------------------------------------- #
# Extraction: Indian and Western notation
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text,value,kind", [
    ("Rs. 1,23,456 crore", 1.23456e12, "currency"),      # Indian grouping + crore
    ("₹1,23,456 crore", 1.23456e12, "currency"),
    ("$1,234,567", 1234567.0, "currency"),               # Western grouping
    ("USD 1.5bn", 1.5e9, "currency"),
    ("Rs 1.2 lakh crore", 1.2e12, "currency"),           # stacked scales
    ("12.4%", 12.4, "percent"),
    ("240 bps", 2.4, "percent"),                          # bps folded to percent
    ("1.5 percentage points", 1.5, "pp"),
    ("6,12,000", 612000.0, "count"),
    ("12k", 12000.0, "count"),
])
def test_extraction(text, value, kind):
    n = one(text)
    assert n.kind == kind
    assert n.value == pytest.approx(value, rel=1e-9)


def test_accounting_negative_keeps_its_scale():
    """'(12.3) crore' - the paren closes before the scale word. An early version
    dropped the scale here and read a Rs 12.3 crore loss as Rs 12.3."""
    n = one("a loss of (12.3) crore")
    assert n.value == pytest.approx(-1.23e8)


def test_fiscal_periods_are_not_quantities():
    nums = extract("Revenue in Q2 FY25 was Rs. 500 crore, up from 2024.")
    periods = [n for n in nums if n.kind == "period"]
    assert len(periods) == 2
    assert all(n.kind != "currency" for n in periods)


def test_normalize_folds_typography():
    assert normalize_text("\u201cabc\u2019s\u201d \u2013 x") == '"abc\'s" - x'


# --------------------------------------------------------------------------- #
# Matching
# --------------------------------------------------------------------------- #

SOURCE = ("Consolidated revenue stood at Rs. 1,23,456 crore against Rs. 1,09,837 "
          "crore. EBITDA was 29,150 crore and margin was 23.6% versus 22.7%.")


@pytest.fixture
def pool():
    return extract(SOURCE)


@pytest.mark.parametrize("claim,rule", [
    ("Rs. 1,23,456 crore", "exact"),
    ("₹1,23,456 crore", "exact"),          # symbol vs "Rs." must not matter
    ("23.6%", "exact"),
    ("29,150 crore", "exact"),
    ("about Rs. 1.2 lakh crore", "rounding"),   # 2 sig figs, coarser precision
])
def test_grounded_figures_match(pool, claim, rule):
    m = match_numeral(one(claim), pool)
    assert m.matched and m.rule == rule


@pytest.mark.parametrize("claim", [
    "Rs. 1,23,459 crore",     # +3 crore: inside any relative band, must still fail
    "Rs. 99,999 crore",
    "23.9%",
    "29,180 crore",
    "45.0%",
])
def test_hallucinated_figures_are_caught(pool, claim):
    """The +3 crore case is the important one. Under a 0.1% relative tolerance —
    which is what this verifier used to use — Rs. 1,23,459 crore passed, because
    0.1% of Rs. 1.23 lakh crore is Rs. 123 crore of slack. Precision-based
    tolerance is what closes that."""
    n = one(claim)
    assert not match_numeral(n, pool).matched
    assert not check_derivation(n, pool).found


def test_derivations_are_recognised(pool):
    """A YoY growth rate is computed, not quoted. Flagging it as ungrounded is
    the verifier being wrong; this test pins that behaviour down."""
    d = check_derivation(one("12.4%"), pool)
    assert d.found and d.relation == "growth_pct"

    d2 = check_derivation(one("13,619 crore"), pool)
    assert d2.found and d2.relation == "difference"

    d3 = check_derivation(one("0.9 percentage points"), pool)
    assert d3.found


def test_derivation_rejects_trivial_relations(pool):
    """A relation that just reproduces one of its operands is not a derivation."""
    d = check_derivation(one("29,150 crore"), pool)
    assert not d.found          # matches directly; must not also 'derive'


def test_table_cells_inherit_the_reporting_scale():
    """A table cell reads its unit off the column header. "| Specialty | 68,120 |"
    under "(Rs. crore)" means Rs. 68,120 crore. Without the document's reporting
    scale, every table-derived figure in an answer looks fabricated."""
    pool = extract("| Segment | Q2 FY25 |\n| Specialty | 68,120 |")
    claim = one("Rs. 68,120 crore")

    m = match_numeral(claim, pool, source_scale=1e7)      # manifest says 'crore'
    assert m.matched and "implied_scale" in m.note

    assert not match_numeral(claim, pool).matched         # and not silently, either


def test_implied_scale_does_not_ground_a_wrong_cell():
    pool = extract("| Segment | Q2 FY25 |\n| Specialty | 68,120 |")
    assert not match_numeral(one("Rs. 71,400 crore"), pool, source_scale=1e7).matched


def test_sign_mismatch_is_flagged_not_hidden():
    pool = extract("The segment reported (450) crore for the quarter.")
    m = match_numeral(one("a profit of 450 crore"), pool)
    assert m.matched and "sign" in m.note


# --------------------------------------------------------------------------- #
# Fiscal periods are identifiers, not quantities
# --------------------------------------------------------------------------- #

@pytest.mark.parametrize("text,year", [
    ("FY26", 2026), ("FY 25", 2025), ("FY-25", 2025), ("FY '25", 2025),
    ("FY2025", 2025), ("fiscal 2026", 2026), ("CY24", 2024),
])
def test_every_fiscal_year_spelling_parses(text, year):
    """Transcripts write these inconsistently. `FY '25` with an apostrophe parsed
    as the bare count 25, so it could never match FY25 and every claim mentioning
    it was flagged."""
    n = [x for x in extract(text) if x.kind == "period"]
    assert n and int(n[0].value) == year


def test_bare_number_with_scale_is_not_a_period():
    n = [x for x in extract("revenue of 25 crore") if x.kind != "period"]
    assert n and n[0].value == pytest.approx(2.5e8)


def test_period_matching_is_granularity_tolerant():
    """A source saying FY26 supports a claim about Q4 FY26 — the quarter is
    unstated, not contradicted."""
    def period(text):
        return [x for x in extract(text) if x.kind == "period"][0]

    src = extract("results for FY26 were strong")
    assert match_numeral(period("Q4 FY26"), src).matched
    assert not match_numeral(period("Q4 FY25"), src).matched


def test_unstated_period_does_not_condemn_a_correct_figure():
    """The bug that dropped six correct answers: the figure matched exactly, the
    period was never named in the source, and the claim was redacted anyway."""
    from ticker.verify.numbers import verify_numbers
    v = verify_numbers(
        "Asian Paints reported 12.4% decorative volume growth in Q4 FY26.",
        "Decorative business delivered 12.4% volume growth during the quarter.")
    assert v.ungrounded == 0            # the figure is grounded
    assert v.periods_unmatched == 1     # and the period gap is still reported


def test_a_genuinely_wrong_figure_is_still_caught():
    from ticker.verify.numbers import verify_numbers
    v = verify_numbers("Book value per share was 623.1 in FY26.",
                       "Book value per share (Rs) 668.0 and debt equity 0.41:1.")
    assert v.ungrounded == 1


def test_table_cells_inherit_a_percent_header():
    """Indian ratio tables put the % in the column header: "Cost to income (%) |
    47.00". Same shape as the currency case, same false-hallucination result if
    the bridge is missing."""
    from ticker.verify.numbers import verify_numbers
    v = verify_numbers(
        "The cost-to-income ratio was 47.00% and the slippage ratio was 1.22%.",
        "| Cost to income (%) | 47.00 |\n| Slippage (%) | 1.22 |")
    assert v.ungrounded == 0 and v.quoted == 2


def test_ratio_notation_is_one_quantity():
    """'0.41:1' is a single ratio. Reading the ':1' as an independent figure put
    an ungrounded numeral on every debt-to-equity claim."""
    nums = [n for n in extract("Debt-to-equity was 0.41:1.") if n.kind != "period"]
    assert len(nums) == 1
    assert nums[0].kind == "ratio" and nums[0].value == pytest.approx(0.41)


def test_bare_quarter_is_a_period_not_the_number_four():
    nums = extract("Volume growth was strong in Q4.")
    assert not [n for n in nums if n.kind == "count"]
    assert [n for n in nums if n.kind == "period"]


def test_unit_bridging_does_not_ground_a_wrong_value():
    from ticker.verify.numbers import verify_numbers
    assert verify_numbers("Cost to income was 52.00%.",
                          "| Cost to income (%) | 47.00 |").ungrounded == 1
