"""Generate synthetic earnings-call PDFs for the test suite.

THESE ARE NOT REAL DOCUMENTS AND NO NUMBER IN THEM IS REAL.

They exist so the pipeline, the verifier and the metrics can be exercised end to
end with no API key and no downloads — and so `pytest` proves the number-grounding
check actually catches a fabricated figure rather than asserting that it would.

Nothing measured on these fixtures goes anywhere near a CV, a README results
table, or a sentence spoken in an interview. Real documents produce real numbers;
this produces a working test harness. The two are kept in different directories
so they can never be confused: fixtures in `tests/fixtures/`, the real corpus in
`data/raw/`.

    python scripts/make_fixtures.py [outdir]
"""

from __future__ import annotations

import os
import sys

from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import mm
from reportlab.platypus import (PageBreak, Paragraph, SimpleDocTemplate, Spacer,
                                Table, TableStyle)

STYLES = getSampleStyleSheet()
BODY = ParagraphStyle("body", parent=STYLES["Normal"], fontSize=9.5, leading=13.5,
                      spaceAfter=6)
H = ParagraphStyle("h", parent=STYLES["Heading2"], fontSize=12, spaceAfter=8)

FIXTURES = [
    {
        "file": "acme_q2fy25_call.pdf",
        "company": "Acme Chemicals Limited",
        "period": "Q2 FY25",
        "financials": {
            "revenue": "1,23,456", "revenue_prior": "1,09,837",
            "ebitda": "29,150", "ebitda_prior": "24,910",
            "margin": "23.6", "margin_prior": "22.7",
            "pat": "14,208", "capex": "18,400", "netdebt": "31,220",
        },
    },
    {
        "file": "borealis_q2fy25_call.pdf",
        "company": "Borealis Retail Limited",
        "period": "Q2 FY25",
        "financials": {
            "revenue": "76,412", "revenue_prior": "68,905",
            "ebitda": "6,340", "ebitda_prior": "5,401",
            "margin": "8.3", "margin_prior": "7.8",
            "pat": "2,905", "capex": "9,120", "netdebt": "12,740",
        },
    },
]


def build_call(spec: dict) -> list:
    co, per, f = spec["company"], spec["period"], spec["financials"]
    S = []
    S.append(Paragraph(f"{co}", STYLES["Title"]))
    S.append(Paragraph(f"Earnings Conference Call — {per}", H))
    S.append(Paragraph("SYNTHETIC TEST FIXTURE — NOT A REAL DOCUMENT",
                       ParagraphStyle("warn", parent=BODY, textColor="#aa0000")))
    S.append(Spacer(1, 6))
    S.append(Paragraph("Prepared Remarks", H))

    S.append(Paragraph(
        "Moderator: Good evening and welcome to the {p} earnings conference call of "
        "{c}. As a reminder, all participant lines are in listen-only mode. I now "
        "hand the conference over to Mr. Rohan Malhotra, Chief Financial Officer."
        .format(p=per, c=co), BODY))

    S.append(Paragraph(
        "Rohan Malhotra: Thank you. Consolidated revenue for the quarter stood at "
        "Rs. {rev} crore, compared with Rs. {revp} crore in the corresponding quarter "
        "of the previous year. EBITDA for the quarter was Rs. {eb} crore against "
        "Rs. {ebp} crore, and the EBITDA margin was {m}% versus {mp}% a year ago. "
        "Profit after tax stood at Rs. {pat} crore.".format(
            rev=f["revenue"], revp=f["revenue_prior"], eb=f["ebitda"],
            ebp=f["ebitda_prior"], m=f["margin"], mp=f["margin_prior"],
            pat=f["pat"]), BODY))

    S.append(Paragraph(
        "Rohan Malhotra: Capital expenditure during the quarter was Rs. {cx} crore, "
        "largely directed towards capacity expansion at our western cluster. Net debt "
        "at the end of the quarter stood at Rs. {nd} crore. We continue to expect "
        "capex intensity to moderate in the second half of the financial year."
        .format(cx=f["capex"], nd=f["netdebt"]), BODY))

    S.append(Spacer(1, 8))
    S.append(Paragraph("Segment performance (Rs. crore)", H))
    data = [["Segment", "Q2 FY25", "Q2 FY24", "Change"],
            ["Specialty products", "68,120", "59,430", "14.6%"],
            ["Commodity products", "41,336", "38,207", "8.2%"],
            ["Other operations", "14,000", "12,200", "14.8%"],
            ["Total", f["revenue"], f["revenue_prior"], "12.4%"]]
    t = Table(data, colWidths=[55 * mm, 32 * mm, 32 * mm, 26 * mm])
    t.setStyle(TableStyle([
        ("GRID", (0, 0), (-1, -1), 0.4, "#888888"),
        ("BACKGROUND", (0, 0), (-1, 0), "#dddddd"),
        ("FONTSIZE", (0, 0), (-1, -1), 8.5),
        ("ALIGN", (1, 1), (-1, -1), "RIGHT")]))
    S.append(t)
    S.append(PageBreak())

    S.append(Paragraph("Question-and-Answer Session", H))
    S.append(Paragraph(
        "Moderator: Thank you. We will now begin the question-and-answer session. "
        "The first question is from the line of Priya Nair from Meridian Securities.",
        BODY))
    S.append(Paragraph(
        "Priya Nair: Thank you for taking my question. Margins improved this quarter, "
        "but raw material costs have been volatile. How should we think about margin "
        "sustainability over the next two quarters?", BODY))
    S.append(Paragraph(
        "Rohan Malhotra: That is a fair question. The {m}% margin this quarter "
        "benefited from a favourable input cost cycle, and roughly 60 basis points of "
        "the improvement came from lower naphtha prices rather than from operating "
        "leverage. We are not guiding to that persisting. A normalised range for the "
        "business is closer to 22% to 23%.".format(m=f["margin"]), BODY))
    S.append(Paragraph(
        "Moderator: The next question is from the line of Arjun Desai from Cavalry "
        "Capital.", BODY))
    S.append(Paragraph(
        "Arjun Desai: On capex — you have spent Rs. {cx} crore this quarter. What is "
        "the full year number and how is it funded?".format(cx=f["capex"]), BODY))
    S.append(Paragraph(
        "Rohan Malhotra: We expect full year capital expenditure of approximately "
        "Rs. 72,000 crore, funded through internal accruals and existing facilities. "
        "We do not anticipate raising equity for this programme.", BODY))
    S.append(Paragraph(
        "Arjun Desai: And on the western cluster specifically, when does it "
        "commission?", BODY))
    S.append(Paragraph(
        "Rohan Malhotra: Mechanical completion is expected by the fourth quarter, with "
        "commercial production ramping through the first half of next year. I would "
        "not model meaningful contribution before then.", BODY))
    S.append(Paragraph(
        "Moderator: Thank you. That concludes our question-and-answer session. I now "
        "hand the conference back to management for closing comments.", BODY))
    S.append(Paragraph(
        "Rohan Malhotra: Thank you all for joining. We look forward to speaking with "
        "you next quarter.", BODY))
    return S


def build_mdna(spec: dict) -> list:
    co, f = spec["company"], spec["financials"]
    S = [Paragraph(co, STYLES["Title"]),
         Paragraph("Management Discussion and Analysis (extract)", H),
         Paragraph("SYNTHETIC TEST FIXTURE — NOT A REAL DOCUMENT",
                   ParagraphStyle("warn", parent=BODY, textColor="#aa0000")),
         Spacer(1, 6)]
    S.append(Paragraph("Industry Structure and Developments", H))
    S.append(Paragraph(
        "The domestic specialty chemicals industry grew at an estimated 9.4% during "
        "the year, supported by import substitution and steady downstream demand. "
        "Capacity additions announced across the industry total approximately "
        "1.8 lakh crore over the next three years, a substantial part of which is "
        "concentrated in the western and southern clusters.", BODY))
    S.append(Paragraph("Financial Performance", H))
    S.append(Paragraph(
        "Consolidated revenue for the year stood at Rs. {rev} crore. Employee benefit "
        "expenses were Rs. 9,880 crore, representing 8.0% of revenue, against "
        "Rs. 8,640 crore in the prior year. Finance costs increased to Rs. 4,210 "
        "crore on account of higher average borrowings.".format(rev=f["revenue"]), BODY))
    S.append(Paragraph("Risks and Concerns", H))
    S.append(Paragraph(
        "The principal risks are feedstock price volatility, currency movement on "
        "imported inputs, and regulatory change affecting effluent norms. A one rupee "
        "movement in the exchange rate affects annual input costs by approximately "
        "Rs. 310 crore, before hedging.", BODY))
    return S


def main(outdir: str = "tests/fixtures") -> None:
    os.makedirs(outdir, exist_ok=True)
    written = []
    for spec in FIXTURES:
        path = os.path.join(outdir, spec["file"])
        SimpleDocTemplate(path, pagesize=A4, topMargin=18 * mm, bottomMargin=18 * mm,
                          leftMargin=18 * mm, rightMargin=18 * mm
                          ).build(build_call(spec))
        written.append(path)

    path = os.path.join(outdir, "acme_fy25_mdna.pdf")
    SimpleDocTemplate(path, pagesize=A4, topMargin=18 * mm, bottomMargin=18 * mm,
                      leftMargin=18 * mm, rightMargin=18 * mm
                      ).build(build_mdna(FIXTURES[0]))
    written.append(path)

    manifest = {
        "management": {"ACME": ["Rohan Malhotra"], "BORL": ["Rohan Malhotra"]},
        "documents": [
            {"doc_id": "acme_q2fy25_call", "company": "Acme Chemicals Limited",
             "ticker": "ACME", "doc_type": "earnings_call", "fiscal_period": "Q2 FY25",
             "period_end": "2024-09-30", "source_url": "synthetic://fixture",
             "file": "acme_q2fy25_call.pdf", "reporting_scale": "crore"},
            {"doc_id": "borl_q2fy25_call", "company": "Borealis Retail Limited",
             "ticker": "BORL", "doc_type": "earnings_call", "fiscal_period": "Q2 FY25",
             "period_end": "2024-09-30", "source_url": "synthetic://fixture",
             "file": "borealis_q2fy25_call.pdf", "reporting_scale": "crore"},
            {"doc_id": "acme_fy25_mdna", "company": "Acme Chemicals Limited",
             "ticker": "ACME", "doc_type": "annual_report_mdna",
             "fiscal_period": "FY25", "period_end": "2025-03-31",
             "source_url": "synthetic://fixture", "file": "acme_fy25_mdna.pdf",
             "reporting_scale": "crore"},
        ],
    }
    import yaml
    with open(os.path.join(outdir, "manifest.yaml"), "w") as fh:
        yaml.safe_dump(manifest, fh, sort_keys=False)
    written.append(os.path.join(outdir, "manifest.yaml"))
    for w in written:
        print("wrote", w)


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "tests/fixtures")
