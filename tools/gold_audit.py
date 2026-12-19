"""Is each eval question actually answerable from the chunks on its gold pages?

A false refusal has three possible causes and they need completely different
fixes:

1. the figure is not in the corpus at all       -> the gold label is wrong
2. it is in the corpus but not on the gold page -> the gold page is wrong
3. it is on the gold page but never retrieved   -> a retrieval problem
4. it is retrieved and the model still refuses  -> a prompt/gate problem

Guessing between these is how an afternoon disappears. This script separates
1-3 mechanically, offline, with no API calls, by taking every number in each
question's `reference` answer and asking where in the corpus it lives.

Usage
-----
    python tools/gold_audit.py evalset/questions.yaml data/processed/chunks.jsonl

Add `--ids core-01,core-07` to restrict to the failures you care about.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

NUM = re.compile(r"\d[\d,]*(?:\.\d+)?\s*%?")

# A fiscal period is not a figure. "FY26", "Q3 FY26", "FY 2025-26" all contain
# digits, and counting them made the audit flag "26" as missing from a gold page
# in nine questions — noise that buried the one real signal. Same distinction the
# extractor and the verifier already make; the audit has to make it too.
PERIOD_CTX = re.compile(r"(?:fy|q[1-4]|h[12]|cy)\s*'?$|"
                        r"(?:fy|q[1-4]|h[12]|cy)\s*'?\d{2,4}\s*-\s*$",
                        re.IGNORECASE)
YEARISH = {"20", "21", "22", "23", "24", "25", "26", "27", "28"}


def is_period_token(text: str, m: re.Match) -> bool:
    before = text[max(0, m.start() - 6):m.start()]
    if PERIOD_CTX.search(before):
        return True
    tok = m.group(0).strip()
    return tok in YEARISH or bool(re.fullmatch(r"(?:19|20)\d{2}", tok))


def digits(s: str) -> str:
    return re.sub(r"[^\d.]", "", s).rstrip(".")


def load_chunks(path: str) -> list[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                out.append(json.loads(line))
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("evalset")
    ap.add_argument("chunks")
    ap.add_argument("--ids", default="")
    a = ap.parse_args()

    raw = yaml.safe_load(Path(a.evalset).read_text(encoding="utf-8")) or {}
    chunks = load_chunks(a.chunks)
    want = {i.strip() for i in a.ids.split(",") if i.strip()}

    # digits -> where they appear
    index: dict[str, list[dict]] = {}
    for c in chunks:
        body = c.get("text", "")
        for m in NUM.finditer(body):
            if is_period_token(body, m):
                continue
            d = digits(m.group(0))
            if len(d.replace(".", "")) >= 2:
                index.setdefault(d, []).append(c)

    print(f"{len(chunks)} chunks indexed\n")
    problems = 0

    for q in raw.get("questions", []):
        qid = str(q.get("id"))
        if want and qid not in want:
            continue
        ref = q.get("reference") or ""
        if not ref:
            continue
        # Unanswerable suites have no gold pages by design. Auditing them asks
        # "why isn't the answer on the page that deliberately doesn't exist",
        # which is how seven of the nine flags in the first run were generated.
        answerable = bool(q.get("answerable", q.get("suite", "core") == "core"))
        if not answerable or not (q.get("gold_pages") or []):
            continue
        gold = {(str(g.get("doc", "")).lower(), p)
                for g in (q.get("gold_pages") or [])
                for p in (g.get("pages") or [])}

        targets = [digits(m.group(0)) for m in NUM.finditer(ref)
                   if not is_period_token(ref, m)]
        targets = [t for t in targets if len(t.replace(".", "")) >= 2]
        if not targets:
            continue

        rows = []
        for t in targets:
            hits = index.get(t, [])
            on_gold = [c for c in hits
                       if any((c.get("doc_id", "").lower(), p) in gold
                              for p in range(c.get("page_start", 0),
                                             c.get("page_end", 0) + 1))]
            if on_gold:
                status = f"on gold page ({len(on_gold)} chunk(s))"
            elif hits:
                where = sorted({f"{c.get('doc_id')}:p{c.get('page_start')}"
                                for c in hits})[:4]
                status = "ELSEWHERE -> " + ", ".join(where)
            else:
                status = "NOT IN CORPUS"
            rows.append((t, status))

        bad = [r for r in rows if not r[1].startswith("on gold")]
        flag = "  " if not bad else "!!"
        print(f"{flag} {qid:<10} gold={sorted(gold) or '(none)'}")
        for t, status in rows:
            mark = "   ok " if status.startswith("on gold") else "   ** "
            print(f"{mark}{t:<14} {status}")
        if bad:
            problems += 1
        print()

    print(f"{problems} question(s) have reference figures that are not on their "
          f"gold pages.")
    print("\nreading:")
    print("  NOT IN CORPUS  -> the reference answer is wrong, or the source "
          "document was never ingested")
    print("  ELSEWHERE      -> the gold_pages label points at the wrong page; "
          "fix the label, not the retriever")
    print("  all on gold    -> the corpus and labels are fine; the failure is "
          "retrieval or generation, so run `ticker explain <id> --text`")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
