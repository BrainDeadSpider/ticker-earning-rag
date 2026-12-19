"""Toggle the judge rubric between the old and revised wording.

Exists so the kappa comparison can be made with one variable moving instead of
two. Between the kappa=0.292 run and the kappa=0.670 run, both the human grades
and the judge rubric changed, so neither can be credited with the improvement.
Holding the corrected human grades fixed and flipping only the rubric turns
"kappa went up" into a measured claim.

Editing the prompt by hand would work and has a bad track record; this makes it
one command, reversible, and impossible to get half-applied.

    python tools/rubric_toggle.py --status
    python tools/rubric_toggle.py --old      # the rubric that double-counted
    python tools/rubric_toggle.py --new      # the revised rubric

Only the INCORRECT clause and the paragraph beneath the label list change.
Everything else in the prompt is untouched, so the two runs differ in exactly the
thing under test.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

PROMPTS = Path("src/ticker/llm/prompts.py")

OLD_BLOCK = """INCORRECT - any stated figure or claim contradicts the reference or the cited \\
excerpts, or is absent from the excerpts. One wrong number makes the whole answer \\
INCORRECT, however well written the rest is.
REFUSED   - the system declined to answer or answered nothing substantive."""

NEW_BLOCK = """INCORRECT - any stated figure or claim contradicts the reference, or contradicts \\
the cited excerpts. One wrong number makes the whole answer INCORRECT, however well \\
written the rest is.
REFUSED   - the system declined to answer or answered nothing substantive.

A figure that matches the reference but does not appear in the cited excerpt is a \\
*citation* problem, not a wrong answer. Do not label it INCORRECT on that basis \\
alone; grade the content, and note the weak citation in your reason. Grounding and \\
citation sufficiency are measured separately and would otherwise be counted twice, \\
once as a grounding failure and again as an answer error."""


def current(text: str) -> str:
    if NEW_BLOCK in text:
        return "new"
    if OLD_BLOCK in text:
        return "old"
    return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--old", action="store_true")
    ap.add_argument("--new", action="store_true")
    ap.add_argument("--status", action="store_true")
    ap.add_argument("--path", default=str(PROMPTS))
    a = ap.parse_args()

    p = Path(a.path)
    if not p.exists():
        print(f"not found: {p}  (run this from the repo root)")
        return 2
    text = p.read_text(encoding="utf-8")
    state = current(text)

    if a.status or not (a.old or a.new):
        print(f"rubric currently: {state}")
        if state == "unknown":
            print("  neither block matched — prompts.py has been edited by hand.")
            print("  Restore it from git before running the ablation.")
            return 1
        print("\n  --old  the rubric that treated 'absent from the excerpts' as INCORRECT")
        print("  --new  the revised rubric that separates citation from correctness")
        return 0

    want = "old" if a.old else "new"
    if state == "unknown":
        print("prompts.py matches neither block; restore from git first.")
        return 1
    if state == want:
        print(f"already {want}; nothing to do")
        return 0

    src, dst = (NEW_BLOCK, OLD_BLOCK) if want == "old" else (OLD_BLOCK, NEW_BLOCK)
    p.write_text(text.replace(src, dst), encoding="utf-8")
    print(f"rubric switched to: {want}")
    print("\nnow run:  ticker eval ; ticker calibrate")
    return 0


if __name__ == "__main__":
    sys.exit(main())
