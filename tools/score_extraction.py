"""Score extraction against tools/extraction_golden.yaml.

Two metrics, applied identically to both pipelines:

presence  the value's digits appear somewhere in the document's text. Weak:
          the digits are nearly always present, just filed under the wrong label.

binding   the label and the value are bound to each other. Procedure: find the
          label, take the text that follows it, and read the number the way a
          model would.
            - if the fact names a period and that period appears in the window,
              the value must be the first number after the period;
            - otherwise the value must simply be the first number after the label.
          A representation that keeps period and value together is rewarded; one
          that does not falls back to the natural reading of a bare row. Neither
          pipeline is given a rule the other cannot satisfy.

bind_error is a binding failure where the number found is the known distractor
(almost always the prior-year column). Counted separately because it is the
expensive failure: a miss produces a refusal, a bind_error produces a confident
wrong answer with a valid citation attached.
"""

from __future__ import annotations

import json, re, sys, unicodedata
from pathlib import Path

import yaml

NUM = re.compile(r"[-–(]?\s*(?:₹|Rs\.?|INR|US\$|\$)?\s*\d[\d,]*(?:\.\d+)?\s*(?:%|bps|:\s*1)?")
WINDOW = 320


def norm(s: str) -> str:
    s = unicodedata.normalize("NFKD", s)
    s = s.replace("\u2013", "-").replace("\u2014", "-").replace("\u2019", "'")
    return re.sub(r"\s+", " ", s).strip().lower()


def numkey(s: str) -> str:
    """Compare numbers by digits + percent, ignoring currency and separators."""
    s = s.strip()
    pct = "%" if "%" in s else ""
    ratio = ":1" if re.search(r":\s*1\b", s) else ""
    digits = re.sub(r"[^\d.]", "", s)
    digits = digits.rstrip(".")
    return digits + pct + ratio


PERIOD_TOK = re.compile(r"(?:fy|q[1-4]|h[12])\s*'?\d{2,4}|"
                        r"\d{4}\s*[-–]\s*\d{2,4}|"
                        r"\bq[1-4]\b|\bh[12]\b|\bfy\b", re.IGNORECASE)


def first_number_after(text: str, pos: int) -> str | None:
    """First *quantity* after pos. A period label is not a quantity.

    "Slippages for Q3 were INR 1,600 crores" must read 1,600, not the 3 in Q3.
    Same rule the extractor uses to tell a header row from a data row, applied
    identically to both pipelines.
    """
    end = min(len(text), pos + WINDOW)
    i = pos
    while i < end:
        m = NUM.search(text, i, end)
        if not m:
            return None
        ctx = text[max(pos, m.start() - 3):m.end() + 3]
        if PERIOD_TOK.search(ctx):
            i = m.end()
            continue
        return m.group(0)
    return None


def score_fact(segments: list[str], fact: dict) -> str:
    label = norm(fact["label"])
    value_k = numkey(fact["value"])
    dist_k = numkey(fact["distractor"]) if fact.get("distractor") else None
    period = norm(fact["period"]) if fact.get("period") else None

    found_label = False
    got = set()
    for seg in segments:
        n = norm(seg)
        start = 0
        while True:
            i = n.find(label, start)
            if i < 0:
                break
            found_label = True
            after = i + len(label)
            anchor = after
            if period:
                p = n.find(period, after, after + WINDOW)
                if p >= 0:
                    anchor = p + len(period)
            tok = first_number_after(n, anchor)
            if tok:
                got.add(numkey(tok))
            start = i + 1

    if value_k in got:
        return "bind"
    if not found_label:
        return "no_label"
    if dist_k and dist_k in got:
        return "bind_error"
    return "miss"


def main(golden_path: str, out_dir: str, docs_arg: str | None = None):
    g = yaml.safe_load(Path(golden_path).read_text())
    speaker_checks = g.pop("speaker_checks", {})
    rows = []
    totals = {}

    for doc_id, spec in g.items():
        facts = spec["facts"]
        for side in ("old", "new"):
            f = Path(out_dir) / f"{side}_{doc_id}.json"
            if not f.exists():
                continue
            blocks = json.load(f.open(encoding="utf-8"))["blocks"]
            segments = [b["text"] for b in blocks]
            full = norm(" \n ".join(segments))
            counts = {"bind": 0, "bind_error": 0, "miss": 0, "no_label": 0,
                      "present": 0, "n": len(facts)}
            detail = []
            for fact in facts:
                r = score_fact(segments, fact)
                counts[r] += 1
                if numkey(fact["value"]) and re.sub(r"[^\d.]", "", fact["value"]) in full.replace(",", ""):
                    counts["present"] += 1
                detail.append((fact["label"], fact.get("period", ""), fact["value"], r))
            totals[(doc_id, side)] = counts
            rows.append((doc_id, side, counts, detail))

    # ---- per-document table ----
    print(f"{'document':<26} {'side':<5} {'bind':>6} {'binderr':>8} {'miss':>6} "
          f"{'nolabel':>8} {'present':>8} {'n':>4}")
    print("-" * 76)
    for doc_id, side, c, _ in rows:
        print(f"{doc_id:<26} {side:<5} {c['bind']:>6} {c['bind_error']:>8} "
              f"{c['miss']:>6} {c['no_label']:>8} {c['present']:>8} {c['n']:>4}")

    # ---- overall ----
    print()
    for side in ("old", "new"):
        agg = {k: 0 for k in ("bind", "bind_error", "miss", "no_label", "present", "n")}
        for (d, s), c in totals.items():
            if s == side:
                for k in agg:
                    agg[k] += c[k]
        if agg["n"]:
            print(f"{side.upper():<4} binding {agg['bind']}/{agg['n']} "
                  f"= {agg['bind']/agg['n']:.1%}   "
                  f"bind_errors {agg['bind_error']}   "
                  f"presence {agg['present']/agg['n']:.1%}")

    # ---- per-fact diff ----
    print("\nfacts that changed status:")
    by = {(d, s): dt for d, s, _, dt in rows}
    for doc_id in g:
        o = by.get((doc_id, "old"))
        n = by.get((doc_id, "new"))
        if not o or not n:
            continue
        for (l, p, v, ro), (_, _, _, rn) in zip(o, n):
            if ro != rn:
                flag = "FIXED " if rn == "bind" else ("REGRESS" if ro == "bind" else "      ")
                print(f"  {flag} {doc_id:<22} {l[:38]:<38} {p:<11} {v:<12} {ro} -> {rn}")

    # ---- speaker attribution control ----
    if speaker_checks:
        print("\nspeaker attribution control (must not regress):")
        for doc_id, checks in speaker_checks.items():
            for side in ("old", "new"):
                f = Path(out_dir) / f"{side}_{doc_id}.json"
                if not f.exists():
                    continue
                txt = norm(" \n ".join(b["text"] for b in json.load(f.open(encoding="utf-8"))["blocks"]))
                ok = sum(1 for c in checks
                         if f"{norm(c['speaker'])}: {norm(c['must_follow'])}" in txt)
                print(f"  {doc_id:<20} {side:<4} {ok}/{len(checks)} labels still attached to their turn")


if __name__ == "__main__":
    if len(sys.argv) < 3:
        print("usage: python tools/score_extraction.py "
              "tools/extraction_golden.yaml <dir with {old,new}_<doc>.json>")
        raise SystemExit(2)
    main(sys.argv[1], sys.argv[2])
