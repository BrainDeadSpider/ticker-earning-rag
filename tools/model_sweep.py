"""Task 1 — run the identical eval across generators, then compare.

The argument this exists to make
--------------------------------
Verification currently looks close to unnecessary: ungrounded numerals sit around
2% on a frontier generator, and the gate removes one claim in forty. That is a
true result and an anticlimax — "I built a verifier and it turned out not to be
needed" is not a reason to put a verifier in a serving path.

The real claim needs a second point on the curve. Hold the corpus, the retriever,
the eval set, the gate and **the judge** fixed, change only the generator, and
measure how the ungrounded rate moves. If a model ten times cheaper fabricates at
several times the rate and the gate cuts it back, then verification is what makes
the cheap model shippable, and that is worth building.

Whatever the numbers say, they say it. A null result here is still a result, and
it is reported the same way.

What is held constant
---------------------
Only `generation.model` changes. The judge stays on the same model, so grades
across runs are comparable. Calibration is deliberately **not** run for the
alternate models: `human_grades.yaml` grades the primary model's answers, and
re-using it against different answers would be meaningless.

Usage
-----
    ticker models                                  # what your key can see
    python tools/model_sweep.py run --models gpt-5.4-nano
    python tools/model_sweep.py run --models gpt-5.4-nano,gpt-4.1-nano
    python tools/model_sweep.py compare

`run` writes reports/context_<model>.json and reports/REPORT_<model>.md per model
and always restores config.yaml, including if the run fails or is interrupted.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

CONFIG = Path("config.yaml")
REPORTS = Path("reports")


# --------------------------------------------------------------------------- #
# config surgery
# --------------------------------------------------------------------------- #
# config.yaml carries hand-tuned settings — chunking.min_tokens among them — that
# have been lost to a careless overwrite before. So: never rewrite the file from a
# template, only substitute the one line, keep a byte-exact copy of the original,
# and restore it in a finally block so an interrupted run cannot leave the config
# pointing at a sweep model.

# A multiline regex is the wrong tool here and was actively dangerous: with
# DOTALL enabled it ran straight from `generation:` into the `judge:` block and
# returned the judge's model, so a sweep would have silently swapped the grader
# instead of the generator. Scanning line by line cannot do that.

def _gen_model_line(lines: list[str]) -> int | None:
    """Index of the `model:` line inside the top-level `generation:` block."""
    inside = False
    for i, ln in enumerate(lines):
        stripped = ln.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if ln[:1] not in " \t":                       # a new top-level key
            inside = stripped.split(":")[0] == "generation"
            continue
        if inside and re.match(r"[ \t]+model[ \t]*:", ln):
            return i
    return None


def read_gen_model(text: str) -> str | None:
    lines = text.splitlines(keepends=True)
    i = _gen_model_line(lines)
    if i is None:
        return None
    value = lines[i].split(":", 1)[1]
    return value.split("#", 1)[0].strip() or None


def set_gen_model(text: str, model: str) -> str:
    lines = text.splitlines(keepends=True)
    i = _gen_model_line(lines)
    if i is None:
        raise SystemExit("could not find generation.model in config.yaml — "
                         "aborting rather than guessing")
    head, _, tail = lines[i].partition(":")
    comment = ""
    if "#" in tail:
        _, _, comment = tail.partition("#")
        comment = "  #" + comment.rstrip("\n")
    newline = "\n" if lines[i].endswith("\n") else ""
    lines[i] = f"{head}: {model}{comment}{newline}"
    out = "".join(lines)

    # Guard: nothing outside that one line may move. In particular the judge
    # model must survive untouched, or grades stop being comparable across runs
    # and the whole sweep is meaningless.
    if out.count("\n") != text.count("\n"):
        raise SystemExit("config edit changed the line count — aborting")
    diff = [(a, b) for a, b in zip(text.splitlines(), out.splitlines()) if a != b]
    if len(diff) != 1:
        raise SystemExit(f"config edit touched {len(diff)} lines, expected 1 — "
                         "aborting")
    return out


def run(cmd: list[str]) -> int:
    print(f"    $ {' '.join(cmd)}")
    return subprocess.run(cmd).returncode


def slug(model: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "-", model)


def cmd_run(a) -> int:
    if not CONFIG.exists():
        raise SystemExit("run this from the repo root (config.yaml not found)")
    original = CONFIG.read_text(encoding="utf-8")
    baseline = read_gen_model(original)
    if baseline is None:
        raise SystemExit("could not find generation.model in config.yaml")
    backup = CONFIG.with_suffix(".yaml.sweepbak")
    backup.write_text(original, encoding="utf-8")
    print(f"baseline generation.model = {baseline}")
    print(f"config backed up to {backup}\n")

    models = [m.strip() for m in a.models.split(",") if m.strip()]
    rc = 0
    try:
        for model in models:
            print(f"=== {model} ===")
            CONFIG.write_text(set_gen_model(original, model), encoding="utf-8")

            # No `ticker calibrate` here on purpose: human_grades.yaml grades the
            # baseline model's answers and means nothing against different ones.
            if run(["ticker", "eval"]) != 0:
                print(f"  eval failed for {model}; moving on")
                rc = 1
                continue
            if run(["ticker", "report"]) != 0:
                rc = 1

            for src, dst in ((REPORTS / "context.json",
                              REPORTS / f"context_{slug(model)}.json"),
                             (REPORTS / "REPORT.md",
                              REPORTS / f"REPORT_{slug(model)}.md")):
                if src.exists():
                    shutil.copy2(src, dst)
                    print(f"    saved {dst}")
            print()
    finally:
        CONFIG.write_text(original, encoding="utf-8")
        print(f"config.yaml restored (generation.model = {baseline})")

    print("\nBaseline artefacts were overwritten by the sweep. Restore them with:")
    print("  ticker eval ; ticker calibrate ; ticker report")
    return rc


# --------------------------------------------------------------------------- #
# comparison
# --------------------------------------------------------------------------- #

def load(path: Path) -> dict | None:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except Exception:                                        # noqa: BLE001
        return None


def cmd_compare(a) -> int:
    files = [REPORTS / "context.json"] + sorted(REPORTS.glob("context_*.json"))
    seen, rows = set(), []
    for f in files:
        ctx = load(f)
        if not ctx:
            continue
        model = ctx.get("gen_model", f.stem)
        if model in seen:
            continue
        seen.add(model)
        g = ctx.get("grounding", {}).get("annotate", {})
        gr = ctx.get("grounding", {}).get("redact", {})
        q = ctx.get("quality", {}).get("annotate", {}).get("dist", {})
        c = ctx.get("cost", {}).get("generate", {})
        rows.append({
            "model": model,
            "judge": ctx.get("judge_model", "?"),
            "ungrounded": g.get("ungrounded_rate_pre_gate"),
            "post": gr.get("ungrounded_rate_post_gate"),
            "retention": gr.get("claim_retention"),
            "numerals": g.get("numerals_drafted"),
            "correct": q.get("correct_rate"),
            "refused": q.get("counts", {}).get("REFUSED"),
            "usd_call": c.get("cost_per_call_list"),
            "usd_run": c.get("cost_usd_list"),
        })

    if not rows:
        print("no context files found — run the sweep first")
        return 1

    def f(x, n=3):
        return "-" if x is None else (f"{x:.{n}f}" if isinstance(x, float) else str(x))

    print(f"{'generator':<22}{'ungrounded':>11}{'post-gate':>11}{'retention':>11}"
          f"{'numerals':>10}{'correct':>9}{'refused':>9}{'$/query':>10}")
    print("-" * 93)
    for r in rows:
        print(f"{r['model'][:21]:<22}{f(r['ungrounded']):>11}{f(r['post']):>11}"
              f"{f(r['retention']):>11}{f(r['numerals']):>10}{f(r['correct']):>9}"
              f"{f(r['refused']):>9}{f(r['usd_call'], 4):>10}")

    judges = {r["judge"] for r in rows}
    print(f"\njudge: {', '.join(sorted(judges))}"
          + ("   <-- WARNING: judges differ, grades are not comparable"
             if len(judges) > 1 else "   (constant across runs, as required)"))

    base = rows[0]
    for r in rows[1:]:
        if base["ungrounded"] and r["ungrounded"] is not None:
            ratio = r["ungrounded"] / base["ungrounded"] if base["ungrounded"] else None
            cost = (base["usd_call"] / r["usd_call"]) if r.get("usd_call") else None
            print(f"\n{r['model']} vs {base['model']}:")
            if ratio:
                print(f"  ungrounded rate  {ratio:.1f}x")
            if cost:
                print(f"  cost per query   {cost:.1f}x cheaper")
            if r["post"] is not None:
                print(f"  after the gate   {r['post']:.3f} ungrounded "
                      f"at {f(r['retention'])} retention")

    print("\nWrite up whichever way it lands. If the cheap model fabricates more "
          "and the gate\ncuts it back, that is the business case for verification "
          "in the serving path. If it\ndoes not, say so — a measured null result "
          "is still a result.")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    r = sub.add_parser("run")
    r.add_argument("--models", required=True, help="comma-separated model ids")
    r.set_defaults(fn=cmd_run)
    c = sub.add_parser("compare")
    c.set_defaults(fn=cmd_compare)
    a = ap.parse_args()
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
