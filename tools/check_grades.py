"""Mechanical consistency check on human grades. Judgement stays with the human.

Cohen's kappa is only interpretable if both graders were applying the same label
set to the same events. This checks the one part of that which is mechanical and
not a matter of opinion: **REFUSED describes what the system did, not how good it
was.** An item that produced a substantive answer cannot be REFUSED, whatever one
thinks of the answer, and an item that produced `[no answer]` cannot be anything
else.

That distinction matters more than it sounds. A handful of REFUSED labels placed
on answered items pushes kappa down for a reason that is not a finding, and buries
the disagreements that are.

This script never suggests a label. It only reports labels that contradict the
run itself, plus the marginals — because a grader who used four categories
against one who used two produces a low kappa on rubric usage alone.

    python tools/check_grades.py
    python tools/check_grades.py --human evalset/human_grades.yaml
"""

from __future__ import annotations

import argparse
import json
from collections import Counter
from pathlib import Path

import yaml

VALID = {"CORRECT", "PARTIAL", "INCORRECT", "REFUSED"}
NO_ANSWER = "[no answer]"


def load_grades(path: str) -> dict[str, str]:
    raw = yaml.safe_load(Path(path).read_text(encoding="utf-8")) or {}
    g = raw.get("grades", raw)
    return {str(k): (str(v).strip().upper() if v else "") for k, v in g.items()}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--human", default="evalset/human_grades.yaml")
    ap.add_argument("--judge", default="reports/eval_runs/judge_grades.yaml")
    ap.add_argument("--runs", default="reports/eval_runs/hybrid_annotate.jsonl")
    ap.add_argument("--suite", default="core",
                    help="only this suite is human-graded; others are not "
                         "expected in human_grades.yaml")
    a = ap.parse_args()

    human = load_grades(a.human)
    judge = load_grades(a.judge) if Path(a.judge).exists() else {}

    rows = {}
    with open(a.runs, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            r = json.loads(line)
            # Only the graded suite counts. The refusal and adversarial suites
            # are scored by abstention, not by label, so listing them as
            # "ungraded" was noise — ten false alarms in the first run.
            if (r["item"].get("suite") or "core") == a.suite:
                rows[r["item"]["id"]] = r

    problems = 0
    print(f"{len(human)} human grades against {len(rows)} run items\n")

    for iid, label in sorted(human.items()):
        r = rows.get(iid)
        if r is None:
            print(f"  !! {iid:<10} graded, but not present in the run")
            problems += 1
            continue
        if not label:
            print(f"  !! {iid:<10} no label")
            problems += 1
            continue
        if label not in VALID:
            print(f"  !! {iid:<10} label {label!r} is not one of {sorted(VALID)}")
            problems += 1
            continue

        text = (r.get("output", {}).get("text") or "").strip()
        refused = (not text) or text.startswith(NO_ANSWER)

        if label == "REFUSED" and not refused:
            print(f"  !! {iid:<10} graded REFUSED, but the system answered:")
            print(f"                {text[:110]}...")
            print("                REFUSED describes what the system did. If the answer is")
            print("                wrong or incomplete, that is INCORRECT or PARTIAL.")
            problems += 1
        elif label != "REFUSED" and refused:
            print(f"  !! {iid:<10} graded {label}, but the system returned no answer")
            problems += 1

    missing = sorted(set(rows) - set(human))
    if missing:
        print(f"\n  !! ungraded items: {', '.join(missing)}")
        problems += len(missing)

    hm, jm = Counter(human.values()), Counter(judge.values())
    print("\nlabel usage")
    print(f"  {'label':<11}{'human':>7}{'judge':>7}")
    for lab in sorted(VALID):
        print(f"  {lab:<11}{hm.get(lab, 0):>7}{jm.get(lab, 0):>7}")

    unused = [l for l in VALID if hm.get(l, 0) == 0 and jm.get(l, 0) > 0]
    if unused:
        print(f"\n  note: the judge used {', '.join(sorted(unused))} and you never did.")
        print("        Two graders using different parts of the label set disagree on")
        print("        rubric interpretation before they disagree on any answer, and")
        print("        kappa cannot tell those apart. Worth a second pass on the")
        print("        rubric wording rather than on the items.")

    print(f"\n{problems} issue(s). "
          + ("Fix these, re-run `ticker calibrate`, then read kappa."
             if problems else "Grades are internally consistent with the run."))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
