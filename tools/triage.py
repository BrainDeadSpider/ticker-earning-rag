"""Dump `ticker explain` for every failing item into one file.

The remaining failures are no longer in ingest or verification, so they cannot
be diagnosed from the report alone. This collects the evidence for all of them
in one pass instead of nine separate terminal scrollbacks.

    python tools/triage.py core-01 core-07 core-09 core-16 core-17 adv-01
"""
from __future__ import annotations

import subprocess
import sys
from pathlib import Path

OUT = Path("reports/triage.txt")


def main(ids: list[str]) -> int:
    if not ids:
        ids = ["core-01", "core-07", "core-09", "core-16", "core-17", "adv-01"]
    parts = []
    for i in ids:
        for gate in ("annotate",):
            cmd = ["ticker", "explain", i, "--gate", gate, "--text"]
            print("  " + " ".join(cmd))
            r = subprocess.run(cmd, capture_output=True, text=True,
                               encoding="utf-8", errors="replace")
            parts.append(f"\n{'=' * 78}\n{i}  (gate={gate})\n{'=' * 78}\n"
                         + (r.stdout or "") + (r.stderr or ""))
    OUT.parent.mkdir(parents=True, exist_ok=True)
    OUT.write_text("\n".join(parts), encoding="utf-8")
    print(f"\nwrote {OUT}  ({OUT.stat().st_size} bytes) — send me this file")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
