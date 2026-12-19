"""Run a genuine cross-vendor LLM judge calibration against blind human grades.

Grades the saved OpenAI generator outputs (`reports/eval_runs/hybrid_annotate.jsonl`)
using a judge model from a *different* vendor (Google Gemini, Anthropic Claude,
or an OpenAI-compatible open-weight provider), then computes Cohen's kappa,
raw agreement, confusion matrices, and 2,000-sample bootstrap CIs against
`evalset/human_grades.yaml` side-by-side with the baseline OpenAI judge.

Usage:
    python tools/run_cross_vendor_judge.py                     # auto-detect key
    python tools/run_cross_vendor_judge.py --provider gemini --model gemini-2.5-flash
    python tools/run_cross_vendor_judge.py --provider anthropic --model claude-sonnet-5
    python tools/run_cross_vendor_judge.py --provider mock     # offline dry-run
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT))

from evalkit.calibration import agreement, interpret_kappa, split_items
from evalkit.report import ci, confusion_table, section, table
from evalkit.runner import LLMJudge
from evalkit.types import EvalItem, SystemOutput

from ticker.config import Config
from ticker.evaluate import load_human_grades
from ticker.llm.client import LLMClient
from ticker.llm.prompts import JUDGE_SCHEMA, JUDGE_SYSTEM, build_judge_user


def _load_dotenv(path: Path) -> None:
    if not path.exists():
        return
    for raw in path.read_text(encoding="utf-8-sig").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip().strip('"').strip("'")
        if k and v and k not in os.environ:
            os.environ[k] = v


def _detect_cross_vendor(gen_provider: str) -> tuple[str, str]:
    """Pick a judge provider strictly different from the generator provider."""
    candidates = [
        ("gemini", "gemini-3.6-flash", ("GEMINI_API_KEY", "GOOGLE_API_KEY")),
        ("anthropic", "claude-sonnet-4-5", ("ANTHROPIC_API_KEY",)),
        ("openai_compat", os.environ.get("OPENAI_COMPAT_MODEL", "llama-3.3-70b-versatile"),
         ("OPENAI_COMPAT_API_KEY",)),
    ]
    for prov, model, env_vars in candidates:
        if prov == gen_provider:
            continue
        if any(os.environ.get(k) for k in env_vars):
            return prov, model
    return "", ""


def load_saved_records(path: Path) -> list[tuple[EvalItem, SystemOutput, dict]]:
    rows = []
    with open(path, encoding="utf-8") as fh:
        for line in fh:
            if not line.strip():
                continue
            raw = json.loads(line)
            it = raw["item"]
            out = raw["output"]
            item = EvalItem(
                id=it["id"],
                query=it["query"],
                reference=it.get("reference", ""),
                suite=it.get("suite", "core"),
                answerable=bool(it.get("answerable", True)),
                relevant=set(it.get("relevant", [])),
                tags=it.get("tags", []),
                labels=it.get("labels", {}),
            )
            sys_out = SystemOutput(
                item_id=out["item_id"],
                text=out.get("text", ""),
                retrieved=out.get("retrieved", []),
                refused=bool(out.get("refused", False)),
                evidence=out.get("evidence", []),
                meta=out.get("meta", {}),
                error=out.get("error", ""),
            )
            rows.append((item, sys_out, raw.get("grades", {})))
    return rows


def run_calibration(
    provider: str,
    model: str,
    *,
    records_path: Path,
    human_path: Path,
    cache_dir: Path,
    seed: int = 7,
) -> dict:
    human = load_human_grades(str(human_path))
    rows = load_saved_records(records_path)
    core_rows = [(it, out, g) for it, out, g in rows if it.id in human]

    client = LLMClient(provider=provider, cache_dir=str(cache_dir))
    judge = LLMJudge(
        client=client,
        model=model,
        system_prompt=JUDGE_SYSTEM,
        schema=JUDGE_SCHEMA,
        build_user=build_judge_user,
        stage="cross_vendor_judge",
        max_tokens=1000,
    )

    judge_grades: dict[str, str] = {}
    judge_reasons: dict[str, str] = {}
    baseline_grades: dict[str, str] = {}
    errors: list[dict] = []

    for item, out, prev_grades in core_rows:
        for gk, gv in prev_grades.items():
            if gk.startswith("judge:"):
                baseline_grades[item.id] = gv["label"]
                break
        grade = judge(item, out)
        if grade.label == "ERROR":
            errors.append({"id": item.id, "error": grade.reason})
        else:
            judge_grades[item.id] = grade.label
            judge_reasons[item.id] = grade.reason

    common_ids = sorted(set(human) & set(judge_grades))
    dev_ids, hold_ids = split_items(common_ids, dev_frac=0.5, seed=seed)

    def _subset(d: dict[str, str], keep: list[str]) -> dict[str, str]:
        ks = set(keep)
        return {k: v for k, v in d.items() if k in ks}

    cal = {
        "all": agreement(human, judge_grades, split="all", seed=seed).as_dict(),
        "dev": agreement(_subset(human, dev_ids), _subset(judge_grades, dev_ids),
                         split="dev", seed=seed).as_dict(),
        "holdout": agreement(_subset(human, hold_ids), _subset(judge_grades, hold_ids),
                             split="holdout", seed=seed).as_dict(),
    }
    inter_judge = None
    if baseline_grades:
        inter_judge = agreement(baseline_grades, judge_grades,
                                split="cross_vs_baseline", seed=seed).as_dict()

    return {
        "generator": {"provider": "openai", "model": "gpt-5.6-terra"},
        "judge": {"provider": provider, "model": model},
        "n_evaluated": len(core_rows),
        "n_graded": len(judge_grades),
        "errors": errors,
        "grades": {
            iid: {
                "human": human[iid],
                "cross_vendor_judge": judge_grades.get(iid, "ERROR"),
                "baseline_openai_judge": baseline_grades.get(iid, ""),
                "reason": judge_reasons.get(iid, ""),
            }
            for iid in sorted(human)
        },
        "calibration": cal,
        "inter_judge_agreement": inter_judge,
        "cost": client.ledger.summary("cross_vendor_judge"),
    }


def render_markdown(res: dict) -> str:
    j = res["judge"]
    g = res["generator"]
    lines = [
        "# TICKER — Cross-Vendor LLM Judge Calibration Report",
        "",
        f"_Generator: `{g['provider']}:{g['model']}` · Cross-Vendor Judge: `{j['provider']}:{j['model']}` · "
        f"Graded: {res['n_graded']}/{res['n_evaluated']} core questions._",
        "",
        "> Purpose: eliminate same-vendor self-preference bias by grading OpenAI generator outputs "
        "with an independent vendor model against the same blind human labels (`evalset/human_grades.yaml`).",
    ]
    blocks = []
    for sp in ("all", "dev", "holdout"):
        agr = res["calibration"].get(sp)
        if not agr or not agr.get("n"):
            continue
        blocks.append(
            f"**{sp}** (n={agr['n']}) — raw agreement "
            f"{ci(agr['raw_agreement'], *agr['raw_ci'], pct=True)}, "
            f"Cohen's κ {ci(agr['cohens_kappa'], *agr['kappa_ci'])} "
            f"→ _{interpret_kappa(agr['cohens_kappa'])}_\n\n"
            + confusion_table(agr["confusion"], agr["labels"])
        )
    lines.append(section("1. Cross-Vendor Calibration Against Blind Human Grades", "\n\n".join(blocks)))

    ij = res.get("inter_judge_agreement")
    if ij and ij.get("n"):
        lines.append(section(
            "2. Inter-Judge Agreement (OpenAI Baseline Judge vs. Cross-Vendor Judge)",
            f"Raw agreement: **{ij['raw_agreement']*100:.1f}%**, "
            f"Cohen's κ: **{ij['cohens_kappa']:.3f}** ({interpret_kappa(ij['cohens_kappa'])}).\n\n"
            + confusion_table(ij["confusion"], ij["labels"]),
        ))

    rows = []
    for iid, row in res["grades"].items():
        if row["human"] != row["cross_vendor_judge"]:
            rows.append([iid, row["human"], row["cross_vendor_judge"],
                         row["baseline_openai_judge"], row["reason"][:120]])
    if rows:
        lines.append(section(
            "3. Disagreement Audit (Human vs. Cross-Vendor Judge)",
            table(["item", "human", "cross-vendor", "openai judge", "judge reason"], rows, align="llll l"),
        ))
    else:
        lines.append(section("3. Disagreement Audit", "Zero disagreements between human and cross-vendor judge."))

    cost = res.get("cost", {})
    if cost.get("n"):
        lines.append(section(
            "4. Judge Cost & Latency",
            table(
                ["calls", "in_tokens", "out_tokens", "USD list", "p50 ms", "p95 ms", "cache_hit"],
                [[cost["n"], cost["input_tokens"], cost["output_tokens"],
                  cost["cost_usd_list"], cost["latency_p50_ms"],
                  cost["latency_p95_ms"], cost["cache_hit_rate"]]],
            ),
        ))
    return "\n".join(lines) + "\n"


def main() -> int:
    _load_dotenv(ROOT / ".env")
    cfg = Config.load(str(ROOT / "config.yaml"))

    ap = argparse.ArgumentParser(description="Run cross-vendor LLM judge calibration.")
    ap.add_argument("--provider", default="", help="gemini | anthropic | openai_compat | mock")
    ap.add_argument("--model", default="", help="Judge model name")
    ap.add_argument("--records", default=str(ROOT / "reports" / "eval_runs" / "hybrid_annotate.jsonl"))
    ap.add_argument("--human", default=str(ROOT / "evalset" / "human_grades.yaml"))
    ap.add_argument("--out-json", default=str(ROOT / "reports" / "cross_vendor_calibration.json"))
    ap.add_argument("--out-md", default=str(ROOT / "reports" / "CROSS_VENDOR_JUDGE.md"))
    args = ap.parse_args()

    gen_provider = cfg.get("generation.provider", "openai")
    provider = args.provider
    model = args.model
    if not provider:
        provider, model = _detect_cross_vendor(gen_provider)
    if not provider:
        print(
            "ERROR: No second-vendor API key found in environment or .env.\n"
            "Set GEMINI_API_KEY (free tier at aistudio.google.com) or ANTHROPIC_API_KEY "
            f"in {ROOT / '.env'}, then re-run:\n"
            "  python tools/run_cross_vendor_judge.py --provider gemini --model gemini-2.5-flash",
            file=sys.stderr,
        )
        return 2
    if not model:
        model = {"gemini": "gemini-2.5-flash", "anthropic": "claude-sonnet-4-5",
                 "mock": "mock"}.get(provider, "gemini-2.5-flash")
    if provider == gen_provider:
        print(f"WARNING: judge provider {provider!r} matches generator provider {gen_provider!r}!",
              file=sys.stderr)

    res = run_calibration(
        provider=provider,
        model=model,
        records_path=Path(args.records),
        human_path=Path(args.human),
        cache_dir=ROOT / cfg.get("paths.cache", ".cache/llm"),
        seed=int(cfg.get("seed", 7)),
    )
    if provider != "mock":
        Path(args.out_json).write_text(json.dumps(res, indent=2), encoding="utf-8")
        Path(args.out_md).write_text(render_markdown(res), encoding="utf-8")
    all_agr = res["calibration"]["all"]
    print(f"Cross-vendor judge ({provider}:{model}) finished: "
          f"n={all_agr['n']} raw={all_agr['raw_agreement']*100:.1f}% "
          f"kappa={all_agr['cohens_kappa']:.3f} errors={len(res['errors'])}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
