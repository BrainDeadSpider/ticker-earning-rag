"""Round-trip guard: every figure the extractor emits must survive `extract()`.

Why this exists
---------------
The keyed-line format was written for BM25 and for the generator, and never
checked against `numerics.extract()`. It used a colon:

    Net Interest Margin - FY 2025-26: 4.60%; FY 2024-25: 4.96%

`extract()` reads `26: 4.60` as the ratio 26:4.60 = 5.652 — the same rule that
correctly parses a debt-to-equity figure of `0.41:1`. So the percent numerals
vanished, the verifier could not ground a figure that was sitting right there,
and the ungrounded rate went *up* as a direct result of a change meant to help.

The lesson generalises past that one bug: the chunk text is not just something a
model reads, it is the input to the verifier, and any change to its shape is a
change to grounding. This script makes that a test rather than a hope.

Usage
-----
    python tools/check_numerals.py _extract_eval/new_kotak_annual_mdna.json

Fails loudly if a table block emits a percentage, currency figure or count that
`extract()` cannot recover with the right kind.
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ticker.numerics import extract  # noqa: E402

# Figures as they appear in a keyed line, e.g. "FY 2025-26 = 4.60%".
VALUE = re.compile(r"=\s*([^;\n]+)")
PCT = re.compile(r"\d[\d,]*(?:\.\d+)?\s*%")
MONEY = re.compile(r"\d[\d,]{2,}(?:\.\d+)?")


def check(path: str) -> int:
    blocks = json.load(open(path, encoding="utf-8"))["blocks"]
    tables = [b for b in blocks if b["kind"] == "table"]
    bad: list[tuple[int, str, str]] = []
    kinds = Counter()
    checked = 0

    for b in tables:
        for line in b["text"].split("\n"):
            if " = " not in line:
                continue
            for raw in VALUE.findall(line):
                raw = raw.strip()
                want = None
                if PCT.fullmatch(raw):
                    want = {"percent", "pp"}
                elif MONEY.fullmatch(raw):
                    want = {"count", "currency"}
                if want is None:
                    continue
                checked += 1
                got = {n.kind for n in extract(raw)}
                kinds.update(got)
                if not (got & want):
                    bad.append((b["page"], raw, ",".join(sorted(got)) or "NOTHING"))

    print(f"{Path(path).name}: {len(tables)} table blocks, {checked} figures checked")
    print("  kinds recovered:", dict(kinds))
    if bad:
        print(f"  FAIL {len(bad)} figures did not round-trip:")
        for page, raw, got in bad[:15]:
            print(f"    p{page}  {raw!r} -> {got}")
        return 1
    print("  OK  every emitted figure round-trips with the expected kind")
    return 0


if __name__ == "__main__":
    if len(sys.argv) < 2:
        print("usage: python tools/check_numerals.py <blocks.json> [more.json ...]")
        raise SystemExit(2)
    raise SystemExit(max(check(p) for p in sys.argv[1:]))
