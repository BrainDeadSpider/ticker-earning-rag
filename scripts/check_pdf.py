"""Check a PDF before it goes in the corpus.

    python scripts/check_pdf.py data/raw/eternal_annual_mdna.pdf
    python scripts/check_pdf.py data/raw          (checks every PDF in a folder)

Answers the only three questions that matter at intake:

  1. Does it have a text layer, or is it a scan? A scan contributes nothing and
     silently shrinks your corpus below what you claim it is.
  2. Does it look like a transcript — named speakers, a Q&A section?
  3. Roughly how much usable text is in it?

Run this on every download. It is thirty seconds that saves you discovering a
dead document after you have written eval questions against it.
"""

from __future__ import annotations

import os
import re
import sys
import warnings

warnings.filterwarnings("ignore")

SPEAKER = re.compile(r"^\s*[A-Z][A-Za-z.'\-]*(?:\s+[A-Z][A-Za-z.'\-]*){0,4}\s*:\s+\S",
                     re.MULTILINE)
QA = re.compile(r"question[\s\-]and[\s\-]answer|\bq\s*&\s*a\b|question.{0,20}session",
                re.IGNORECASE)


def check(path: str) -> bool:
    import pdfplumber

    name = os.path.basename(path)
    try:
        with pdfplumber.open(path) as pdf:
            pages = len(pdf.pages)
            texts, tables = [], 0
            for pg in pdf.pages:
                texts.append(pg.extract_text() or "")
                try:
                    tables += len(pg.find_tables())
                except Exception:
                    pass
    except Exception as e:                                      # noqa: BLE001
        print(f"  [FAIL] {name}: cannot open — {e}")
        return False

    full = "\n".join(texts)
    empty = [i + 1 for i, t in enumerate(texts) if len(t.strip()) < 20]
    chars = len(full)
    speakers = len(set(m.group(0).strip() for m in SPEAKER.finditer(full)))
    has_qa = bool(QA.search(full))
    ok = True

    print(f"\n  {name}")
    print(f"    pages           {pages}")
    print(f"    characters      {chars:,}  ({chars // max(pages,1):,}/page)")

    if len(empty) > max(1, pages * 0.2):
        print(f"    text layer      NO — {len(empty)}/{pages} pages are images")
        print(f"                    >> SCAN. Replace this file. Find the same "
              f"quarter from NSE/BSE, or pick a different quarter.")
        ok = False
    elif empty:
        print(f"    text layer      partial — pages {empty[:8]} are blank/images")
    else:
        print(f"    text layer      yes")

    if chars < 3000 and ok:
        print(f"    >> only {chars:,} characters. This is probably a cover page or "
              f"a press release, not a full document.")
        ok = False

    print(f"    speaker turns   {speakers} distinct" if speakers else
          f"    speaker turns   none found")
    print(f"    Q&A section     {'yes' if has_qa else 'no'}")
    print(f"    tables          {tables}")

    if ok and speakers < 3 and has_qa:
        print("    >> Q&A present but few speakers detected. Check the transcript's "
              "naming style; segmentation may need SPEAKER_RE adjusted.")
    if ok and not speakers and not tables:
        print("    >> no speakers and no tables — fine for MD&A prose, wrong for a "
              "transcript.")
    return ok


def main() -> None:
    if len(sys.argv) < 2:
        sys.exit(__doc__)
    target = sys.argv[1]
    paths = ([os.path.join(target, f) for f in sorted(os.listdir(target))
              if f.lower().endswith(".pdf")] if os.path.isdir(target) else [target])
    if not paths:
        sys.exit(f"no PDFs found at {target}")

    bad = [p for p in paths if not check(p)]
    print("\n" + "-" * 60)
    print(f"{len(paths) - len(bad)}/{len(paths)} usable")
    if bad:
        print("\nReplace these before running `ticker ingest`:")
        for p in bad:
            print(f"  - {os.path.basename(p)}")
        sys.exit(1)


if __name__ == "__main__":
    main()
