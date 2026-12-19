"""Build a blind worksheet for human grading, so kappa means something.

Section 5 of the report — judge calibration against human grades — is currently
absent, because `human_grades.yaml` grades answers that have since changed. It
cannot be regenerated automatically: the whole value of kappa is that a human
graded independently, and a script that fills in the labels measures nothing.

What a script *can* do is remove the tedium and remove the bias.

Blind by construction
---------------------
The worksheet deliberately omits the judge's label and the judge's reasoning.
Seeing "INCORRECT" before grading anchors the grader toward agreeing, and an
agreement number produced that way is worthless — it measures suggestibility,
not calibration. Grade from the question, the reference and the answer, then run
`ticker calibrate` and let the disagreements be a surprise.

Usage
-----
    python tools/make_grading_sheet.py

Writes:
    reports/grading_sheet.md          - one block per item, blind
    evalset/human_grades.yaml.stub    - fill in the labels, then rename

Labels: CORRECT | PARTIAL | INCORRECT | REFUSED

Rubric — write it down before grading and do not change it mid-pass:
  CORRECT    the answer states what the reference states, and nothing false
  PARTIAL    some of the reference is answered, the rest is missing (not wrong)
  INCORRECT  the answer contradicts the reference or states a false figure
  REFUSED    the system declined to answer

One judgement call to settle up front, because it decides three of your items:
**is a correct answer with an insufficient citation CORRECT or INCORRECT?**
Grade answer content here; grounding and citation quality are measured
separately in section 3. If you disagree with that, fine — but decide now,
write it in the rubric, and apply it to every item.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

LABELS = "CORRECT | PARTIAL | INCORRECT | REFUSED"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", default="reports/eval_runs/hybrid_annotate.jsonl")
    ap.add_argument("--sheet", default="reports/grading_sheet.md")
    ap.add_argument("--stub", default="evalset/human_grades.yaml.stub")
    ap.add_argument("--suite", default="core")
    a = ap.parse_args()

    rows = []
    with open(a.runs, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    items = [r for r in rows
             if (r.get("item", {}).get("suite") or "core") == a.suite]
    items.sort(key=lambda r: r["item"]["id"])

    out = [
        "# Human grading sheet (blind)",
        "",
        f"{len(items)} items from `{a.runs}`. The judge's labels are deliberately",
        "not shown — seeing them first turns kappa into a measure of suggestibility.",
        "",
        f"Labels: **{LABELS}**",
        "",
        "| rubric | meaning |",
        "| :--- | :--- |",
        "| CORRECT | states what the reference states, and nothing false |",
        "| PARTIAL | part of the reference answered, remainder missing (not wrong) |",
        "| INCORRECT | contradicts the reference, or states a false figure |",
        "| REFUSED | the system declined to answer |",
        "",
        "Decide once, before you start: **a correct answer with an insufficient",
        "citation — CORRECT or INCORRECT?** Section 3 measures grounding separately.",
        "Whichever you choose, apply it to every item.",
        "",
        "---",
        "",
    ]

    for r in items:
        it = r["item"]
        ans = (r.get("output", {}).get("text") or "").strip()
        out += [
            f"## {it['id']}",
            "",
            f"**Q.** {it.get('query', '')}",
            "",
            "**Reference**",
            "",
            "> " + (it.get("reference") or "(none)").replace("\n", "\n> "),
            "",
            "**System answer**",
            "",
            "> " + (ans or "(empty)").replace("\n", "\n> "),
            "",
            f"**Your grade:** `________`  ({LABELS})",
            "",
            "---",
            "",
        ]

    Path(a.sheet).parent.mkdir(parents=True, exist_ok=True)
    Path(a.sheet).write_text("\n".join(out), encoding="utf-8")

    stub = ["# Human grades. Written WITHOUT looking at the judge's labels.",
            f"# Labels: {LABELS}",
            "grades:"]
    stub += [f"  {r['item']['id']}: " for r in items]
    Path(a.stub).parent.mkdir(parents=True, exist_ok=True)
    Path(a.stub).write_text("\n".join(stub) + "\n", encoding="utf-8")

    print(f"wrote {a.sheet}   ({len(items)} items)")
    print(f"wrote {a.stub}")
    print("\nnext:")
    print("  1. grade every item in the sheet without opening judge_grades.yaml")
    print("  2. copy your labels into the stub, rename it to human_grades.yaml")
    print("  3. ticker calibrate ; ticker report      # section 5 returns")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
