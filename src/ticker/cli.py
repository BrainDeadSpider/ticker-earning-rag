"""TICKER command line.

    ticker ingest      PDFs  -> blocks -> chunks   (+ a parse report you must read)
    ticker index       chunks -> BM25 + dense
    ticker ask "..."   one question, verified, with citations
    ticker eval        run the suites, write reports/eval_runs/*.jsonl
    ticker calibrate   judge vs human grades, dev/holdout
    ticker report      render reports/REPORT.md from the run artifacts
    ticker demo        the scripted 60-second walkthrough
"""

from __future__ import annotations

import argparse
import json
import os
import sys

# Windows consoles default to a legacy codepage that cannot represent the rupee
# sign. Reconfiguring once here is cheaper than sanitising every string, and it
# fixes rich's own writes too.
for _stream in (sys.stdout, sys.stderr):
    try:
        _stream.reconfigure(encoding="utf-8", errors="replace")
    except Exception:                                        # noqa: BLE001
        pass
from dataclasses import asdict

import yaml

from evalkit.calibration import agreement, split_items
from evalkit.runner import LLMJudge, grade_records, records_to_jsonl, run_suite

from .answer import TickerQA
from .config import Config
from .evaluate import (abstention_metrics, build_report, judge_distribution,
                       load_human_grades, load_items, make_system, _answers,
                       retrieval_ablation)
from .ingest.chunk import chunk_document
from .ingest.pdf_parse import parse_pdf
from .ingest.segment import segment
from .llm.client import LLMClient
from .llm.prompts import JUDGE_SCHEMA, JUDGE_SYSTEM, build_judge_user
from .models import Block, Chunk, DocMeta, read_jsonl, write_jsonl
from .retrieve.index import Retriever
from .verify.gate import verification_stats

try:
    from rich.console import Console
    from rich.table import Table
    _c = Console()
except Exception:                                              # pragma: no cover
    _c = None


def _encodable(msg: str) -> str:
    """Make a string safe for whatever console we were given.

    `ticker explain` died mid-output on Windows because the legacy console is
    cp1252 and the corpus is full of rupee signs and arrows. Losing the
    diagnostic to an encoding error, on the command whose entire job is
    diagnosis, is a bad trade.

    Sanitising *before* printing rather than catching afterwards matters: rich
    has already emitted part of the line by the time it raises, so retrying the
    whole message duplicates the prefix and leaks the markup tags as literal
    text. That is what turned an earlier triage dump into pages of
    "reference:reference:[dim]reference:[/]".
    """
    enc = getattr(sys.stdout, "encoding", None) or "utf-8"
    try:
        msg.encode(enc)
        return msg
    except (UnicodeEncodeError, LookupError):
        return msg.encode(enc, errors="replace").decode(enc, errors="replace")


def say(msg: str, style: str = "") -> None:
    msg = _encodable(msg)
    if _c:
        _c.print(msg, style=style)
    else:
        print(msg)


# --------------------------------------------------------------------------- #

def load_manifest(cfg: Config) -> tuple[list[DocMeta], dict]:
    path = cfg.get("paths.manifest")
    if not os.path.exists(path):
        sys.exit(f"No manifest at {path}. Copy data/manifest.example.yaml and fill it in.")
    with open(path, encoding="utf-8") as fh:
        raw = yaml.safe_load(fh) or {}
    raw_dir = cfg.get("paths.raw")
    metas = []
    known = set(DocMeta.__dataclass_fields__)
    for d in raw.get("documents", []):
        # YAML turns an unquoted 2025-03-31 into a date and 2025 into an int.
        # Everything in DocMeta is declared str, so normalise here rather than
        # discovering it three stages later during serialisation.
        d = {k: (v if isinstance(v, (str, int, float)) or v is None else str(v))
             for k, v in dict(d).items()}
        d = {k: (str(v) if k in ("fiscal_period", "period_end", "ticker") and
                 v is not None else v) for k, v in d.items()}
        fname = d.pop("file", None)
        if fname is None:
            sys.exit(f"manifest entry {d.get('doc_id', '?')} has no `file:` field")
        unknown = set(d) - known
        if unknown:
            sys.exit(f"manifest entry {d.get('doc_id','?')} has unknown field(s): "
                     f"{', '.join(sorted(unknown))}\n"
                     f"Valid fields: {', '.join(sorted(known - {'path', 'pages'}))}")
        metas.append(DocMeta(path=os.path.join(raw_dir, str(fname)), **d))
    return metas, raw.get("management", {})


def load_chunks(cfg: Config) -> list[Chunk]:
    path = os.path.join(cfg.get("paths.processed"), "chunks.jsonl")
    if not os.path.exists(path):
        sys.exit("No chunks found — run `ticker ingest` first.")
    return [Chunk(**r) for r in read_jsonl(path)]


KEY_ENV = {"anthropic": "ANTHROPIC_API_KEY", "openai": "OPENAI_API_KEY"}


def build_client(cfg: Config, provider: str | None = None,
                 mock_mode: str = "extractive", role: str = "generation") -> LLMClient:
    provider = provider or cfg.get(f"{role}.provider") or \
        cfg.get("generation.provider", "anthropic")
    env = KEY_ENV.get(provider)
    if env and not os.environ.get(env):
        say(f"[yellow]{env} not set — falling back to the mock provider. "
            f"Set it, or pass --provider explicitly.[/]")
        provider = "mock"
    return LLMClient(provider=provider, cache_dir=cfg.get("paths.cache"),
                     prices=cfg.get("prices"), mock_mode=mock_mode)


def build_judge_client(cfg: Config, gen_client: LLMClient,
                       mock_mode: str = "extractive") -> LLMClient:
    """The judge may live on a different provider from the generator — that is the
    point of allowing it. Both share one ledger so cost reporting stays in one
    place regardless of how many vendors are involved."""
    jp = cfg.get("judge.provider") or ""
    if not jp or gen_client.provider == "mock":
        return gen_client
    client = build_client(cfg, jp, mock_mode, role="judge")
    client.ledger = gen_client.ledger
    return client


def get_qa(cfg: Config, provider: str | None = None,
           mock_mode: str = "extractive") -> TickerQA:
    chunks = load_chunks(cfg)
    index_dir = cfg.get("paths.index")
    if os.path.exists(os.path.join(index_dir, "bm25.json")):
        r = Retriever.load(index_dir, chunks)
    else:
        say("[yellow]No saved index — building in memory (run `ticker index`).[/]")
        r = Retriever(chunks, cfg.get("retrieval.encoder", "auto"))
    return TickerQA(r, build_client(cfg, provider, mock_mode), cfg)


# --------------------------------------------------------------------------- #
# commands
# --------------------------------------------------------------------------- #

def cmd_ingest(args, cfg: Config) -> None:
    metas, management = load_manifest(cfg)
    out_dir = cfg.get("paths.processed")
    os.makedirs(out_dir, exist_ok=True)

    all_chunks: list[Chunk] = []
    all_blocks: list[Block] = []
    reports = []
    for meta in metas:
        if not os.path.exists(meta.path):
            say(f"[red]missing:[/] {meta.path}")
            continue
        blocks, rep = parse_pdf(meta)
        mgmt = management.get(meta.ticker, []) or management.get(meta.company, [])
        blocks = segment(blocks, meta.doc_type, mgmt)
        meta.pages = rep.pages
        chunks = chunk_document(
            blocks, meta,
            target_tokens=cfg.get("chunking.target_tokens", 420),
            max_tokens=cfg.get("chunking.max_tokens", 700),
            overlap_tokens=cfg.get("chunking.overlap_tokens", 60),
            min_tokens=cfg.get("chunking.min_tokens", 30))
        all_blocks.extend(blocks)
        all_chunks.extend(chunks)
        reports.append(rep)
        flag = " [red]NEEDS OCR[/]" if rep.needs_ocr else ""
        say(f"  {meta.doc_id:32} {rep.pages:3} pages  {len(blocks):4} blocks  "
            f"{rep.tables:3} tables  {len(chunks):4} chunks{flag}")
        if rep.empty_pages:
            say(f"     [yellow]no text layer on pages: "
                f"{rep.empty_pages[:12]}{'...' if len(rep.empty_pages) > 12 else ''}[/]")

    write_jsonl(os.path.join(out_dir, "blocks.jsonl"), all_blocks)
    write_jsonl(os.path.join(out_dir, "chunks.jsonl"), all_chunks)
    write_jsonl(os.path.join(out_dir, "docs.jsonl"), metas)
    with open(os.path.join(out_dir, "parse_report.json"), "w") as fh:
        json.dump([asdict(r) for r in reports], fh, indent=2)

    tables = sum(1 for c in all_chunks if c.kind == "table")
    qa = sum(1 for c in all_chunks if (c.section or "").startswith("Q&A"))
    sizes = sorted(c.n_tokens for c in all_chunks)
    median = sizes[len(sizes) // 2] if sizes else 0
    target = cfg.get("chunking.target_tokens", 420)
    say(f"\n{len(metas)} docs -> {len(all_chunks)} chunks "
        f"({tables} table chunks, {qa} from Q&A). median {median} tokens.")
    if sizes and median < target * 0.35:
        say(f"[yellow]Chunks are small (median {median} vs target {target}). "
            f"Transcripts with many short speaker turns fragment like this: each "
            f"turn is atomic, so retrieval returns less context per hit.[/]")
        say(f"[yellow]Raise `chunking.min_tokens` in config.yaml (try "
            f"{max(120, target // 4)}) and re-run `ticker ingest` — that packs "
            f"consecutive short turns together. Compare Recall@5 both ways and "
            f"keep the better one; that comparison is a result worth reporting.[/]")
    dead = [r.doc_id for r in reports if r.needs_ocr or r.blocks == 0]
    if dead:
        say("")
        say(f"[red]{len(dead)} document(s) produced no usable text: "
            f"{', '.join(dead)}[/]")
        say("[red]These are scans. They are NOT in your corpus — every metric you "
            "report would be measured on a corpus you do not have.[/]")
        say("Replace them with text PDFs (see docs/WINDOWS.md 2.5) and re-run "
            "`ticker ingest`.")
        say("Check any PDF first with:  [cyan]python scripts\\check_pdf.py "
            "data\\raw\\yourfile.pdf[/]")


def cmd_index(args, cfg: Config) -> None:
    chunks = load_chunks(cfg)
    r = Retriever(chunks, args.encoder or cfg.get("retrieval.encoder", "auto"))
    r.save(cfg.get("paths.index"))
    say(f"indexed {len(chunks)} chunks · encoder = [cyan]{r.encoder_name}[/]")


def cmd_ask(args, cfg: Config) -> None:
    qa = get_qa(cfg, args.provider, args.mock_mode)
    ans = qa.ask(args.question, mode=args.mode, top_k=args.top_k,
                 gate_policy=args.gate)
    say("")
    say(qa.render(ans))
    say("")
    t = ans.timings_ms
    say(f"[dim]{ans.status} · retriever={ans.retriever} · gate={ans.gate_policy} · "
        f"retrieve {t.get('retrieve_ms', 0):.0f}ms · generate {t.get('generate_ms', 0):.0f}ms · "
        f"verify {t.get('verify_ms', 0):.0f}ms[/]")
    if args.json:
        print(ans.to_json())


def cmd_eval(args, cfg: Config) -> None:
    qa = get_qa(cfg, args.provider, args.mock_mode)
    items = load_items(os.path.join(cfg.get("paths.evalset"), "questions.yaml"),
                       qa.r.chunks)
    if args.suite != "all":
        items = [i for i in items if i.suite == args.suite]
    if not items:
        sys.exit("No eval items matched. Fill in evalset/questions.yaml.")

    out_dir = os.path.join(cfg.get("paths.reports"), "eval_runs")
    os.makedirs(out_dir, exist_ok=True)

    judge_client = build_judge_client(cfg, qa.client, args.mock_mode)
    judge = LLMJudge(judge_client, cfg.get("judge.model"), JUDGE_SYSTEM, JUDGE_SCHEMA,
                     build_judge_user, max_tokens=cfg.get("judge.max_tokens", 1500))

    ctx: dict = {"n_docs": len({c.doc_id for c in qa.r.chunks}),
                 "n_chunks": len(qa.r.chunks), "encoder": qa.r.encoder_name,
                 "gen_model": cfg.get("generation.model"),
                 "judge_model": cfg.get("judge.model"),
                 "quality": {}, "grounding": {}, "failures": []}

    policies = args.gates.split(",")
    all_records = {}
    for policy in policies:
        say(f"\n[bold]gate = {policy}[/] · {len(items)} items")
        recs = run_suite(items, make_system(qa, args.mode, policy),
                         on_item=lambda r: say(
                             f"  {r.item.id:14} {r.item.suite:11} "
                             f"{'REFUSED' if r.output.refused else 'answered'}",
                             style="dim"))
        core = [r for r in recs if r.item.suite == "core"]
        if core and not args.no_judge:
            grade_records(core, judge, judge.name)
            ctx["quality"][policy] = {"dist": judge_distribution(core, judge.name)}
        ctx["grounding"][policy] = verification_stats(_answers(recs))
        records_to_jsonl(recs, os.path.join(out_dir, f"{args.mode}_{policy}.jsonl"))
        all_records[policy] = recs

        for r in recs:
            a = r.output.meta.get("answer", {})
            for c in a.get("dropped_claims", []):
                ctx["failures"].append({
                    "id": r.item.id, "kind": c.get("verdict", "?"),
                    "detail": c.get("text", "")[:200]})

    primary = all_records[policies[0]]
    ctx["abstention"] = abstention_metrics(primary)
    if not args.no_retrieval:
        say("\n[bold]retrieval ablation[/]")
        ctx["retrieval"] = retrieval_ablation(qa, items)
    ctx["cost"] = {s: qa.client.ledger.summary(s) for s in ("generate", "judge")}

    # judge grades -> disk, so `calibrate` can run without re-querying
    grades = {r.item.id: r.grades[judge.name].label
              for r in all_records[policies[0]]
              if judge.name in r.grades}
    with open(os.path.join(out_dir, "judge_grades.yaml"), "w") as fh:
        yaml.safe_dump({"model": cfg.get("judge.model"), "grades": grades}, fh)

    errs = [(r.item.id, r.output.error) for r in all_records[policies[0]]
            if r.output.error]
    ctx["errors"] = [{"id": i, "detail": e} for i, e in errs]

    with open(os.path.join(cfg.get("paths.reports"), "context.json"), "w") as fh:
        json.dump(ctx, fh, indent=2, default=str)

    if errs:
        say("")
        say(f"[red]{'=' * 62}[/]")
        say(f"[red]{len(errs)} of {len(items)} items FAILED TO GENERATE. These are "
            f"pipeline errors, not model answers.[/]")
        for i, e in errs[:6]:
            say(f"[red]  {i:10} {str(e)[:110]}[/]")
        if len(errs) > 6:
            say(f"[red]  ... and {len(errs) - 6} more[/]")
        say("[red]DO NOT GRADE THIS RUN. A failed API call is not a wrong answer, "
            "and scoring it as one puts a false number in your report.[/]")
        say("[red]Fix the cause, re-run `ticker eval`, then grade.[/]")
        say(f"[red]{'=' * 62}[/]")
    say(f"\nwrote {out_dir}/ and reports/context.json — now run `ticker report`.")


def cmd_calibrate(args, cfg: Config) -> None:
    rep_dir = cfg.get("paths.reports")
    jpath = os.path.join(rep_dir, "eval_runs", "judge_grades.yaml")
    if not os.path.exists(jpath):
        sys.exit("No judge grades yet — run `ticker eval` first.")
    with open(jpath) as fh:
        judge = {k: str(v).upper() for k, v in (yaml.safe_load(fh) or {}).get("grades", {}).items()}
    human = load_human_grades(os.path.join(cfg.get("paths.evalset"), "human_grades.yaml"))
    shared = sorted(set(human) & set(judge))
    if len(shared) < 6:
        sys.exit(f"Only {len(shared)} items have both a human and a judge grade. "
                 f"Grade more in evalset/human_grades.yaml — below ~12 the kappa "
                 f"interval is too wide to report.")

    dev, hold = split_items(shared, dev_frac=args.dev_frac, seed=cfg.get("seed", 7))
    out = {}
    for name, ids in (("all", shared), ("dev", dev), ("holdout", hold)):
        agr = agreement({i: human[i] for i in ids}, {i: judge[i] for i in ids}, split=name)
        out[name] = agr.as_dict()
        say(f"{name:8} n={agr.n:3}  raw={agr.raw:.3f}  κ={agr.kappa:.3f} "
            f"[{agr.kappa_ci[0]:.2f}, {agr.kappa_ci[1]:.2f}]")

    ctx_path = os.path.join(rep_dir, "context.json")
    ctx = json.load(open(ctx_path)) if os.path.exists(ctx_path) else {}
    ctx["calibration"] = out
    with open(ctx_path, "w") as fh:
        json.dump(ctx, fh, indent=2, default=str)
    say("calibration written to reports/context.json")


def cmd_report(args, cfg: Config) -> None:
    ctx_path = os.path.join(cfg.get("paths.reports"), "context.json")
    if not os.path.exists(ctx_path):
        sys.exit("No reports/context.json — run `ticker eval` first.")
    with open(ctx_path) as fh:
        ctx = json.load(fh)
    md = build_report(ctx)
    out = os.path.join(cfg.get("paths.reports"), "REPORT.md")
    with open(out, "w", encoding="utf-8") as fh:
        fh.write(md + "\n")
    say(f"wrote {out} ({len(md.splitlines())} lines)")


def cmd_demo(args, cfg: Config) -> None:
    """The 60-second walkthrough: a grounded answer, a redaction, a refusal."""
    qa = get_qa(cfg, args.provider, args.mock_mode)
    script = args.questions or [
        "What was consolidated revenue this quarter and how did it change year on year?",
        "What did management say about margin pressure in the Q&A?",
        "What is the company's market share in Brazil?",
    ]
    for i, q in enumerate(script, 1):
        say(f"\n[bold cyan]{i}. {q}[/]")
        ans = qa.ask(q, gate_policy=cfg.get("verification.gate_policy", "redact"))
        say(qa.render(ans))
        say(f"[dim]  status={ans.status} · {ans.timings_ms.get('total_ms', 0):.0f}ms[/]")


def cmd_models(args, cfg: Config) -> None:
    """List model ids the API key can actually see.

    Model names drift between releases and a wrong string in config.yaml fails
    deep inside a request. Ask the provider instead of guessing."""
    provider = args.provider or cfg.get("generation.provider", "anthropic")
    try:
        if provider == "openai":
            import openai
            ids = [m.id for m in openai.OpenAI().models.list().data]
        elif provider == "anthropic":
            import anthropic
            ids = [m.id for m in anthropic.Anthropic().models.list(limit=100).data]
        else:
            ids = ["mock"]
    except Exception as e:                                     # noqa: BLE001
        sys.exit(f"could not list models for {provider}: {e}\n"
                 f"Check that {KEY_ENV.get(provider, 'the API key')} is set.")

    chat = [i for i in sorted(ids)
            if not any(k in i.lower() for k in
                       ("embed", "whisper", "tts", "dall", "audio", "image",
                        "moderation", "realtime", "transcribe", "sora"))]
    say(f"[bold]{provider}[/] — {len(chat)} text models visible to this key:\n")
    for i in chat:
        priced = " [dim](priced in config)[/]" if i in (cfg.get("prices") or {}) else ""
        say(f"  {i}{priced}")
    say("\n[dim]Put the one you want in config.yaml under generation.model / "
        "judge.model, and add its per-million-token price under `prices`.[/]")


def cmd_find(args, cfg: Config) -> None:
    """Plain keyword search over the ingested corpus — Ctrl+F across 12 PDFs.

    This is deliberately NOT the hybrid retriever. Labelling `gold_pages` from the
    output of the system you are about to evaluate is circular: the gold set
    inherits the retriever's blind spots, and Recall@k measures agreement with
    itself. Exhaustive substring matching has no ranking and no blind spots, so
    using it to locate a page is a lookup, not a leak.
    """
    chunks = load_chunks(cfg)
    needle = " ".join(args.text).lower()
    if not needle:
        sys.exit('usage: ticker find "net interest margin"')

    hits = []
    for c in chunks:
        low = c.text.lower()
        if needle in low:
            i = low.index(needle)
            hits.append((c, c.text[max(0, i - 90):i + len(needle) + 130]))
    if args.doc:
        hits = [h for h in hits if args.doc.lower() in h[0].doc_id.lower()]

    if not hits:
        say(f"[yellow]no chunk contains {needle!r}[/]")
        say("[dim]Try fewer words, or a different phrasing. If you are certain it "
            "is in the PDF but not here, that is an ingest problem worth "
            "knowing about — check `ticker stats`.[/]")
        return

    say(f"[bold]{len(hits)} chunk(s) contain {needle!r}[/]\n")
    for c, snip in hits[:args.limit]:
        pages = (f"p.{c.page_start}" if c.page_start == c.page_end
                 else f"pp.{c.page_start}-{c.page_end}")
        who = f" · {c.speaker}" if c.speaker else ""
        say(f"[cyan]{c.doc_id}[/]  {pages}  [dim]{c.section or ''}{who}[/]")
        say(f"  …{' '.join(snip.split())}…\n")
    if len(hits) > args.limit:
        say(f"[dim]+{len(hits) - args.limit} more — narrow with --doc or --limit[/]")
    say("[dim]gold_pages uses the page number above. Confirm the figure in the "
        "PDF before writing it into `reference`.[/]")


def cmd_evalset(args, cfg: Config) -> None:
    """Validate evalset/questions.yaml and report what is still unfilled."""
    import yaml as _yaml
    path = os.path.join(cfg.get("paths.evalset"), "questions.yaml")
    try:
        with open(path, encoding="utf-8") as fh:
            raw = _yaml.safe_load(fh) or {}
    except Exception as e:                                      # noqa: BLE001
        sys.exit(f"questions.yaml did not parse: {e}\n"
                 f"Almost always an indentation slip or a missing space after a colon.")

    qs = raw.get("questions", [])
    ids = [q.get("id") for q in qs]
    dupes = {i for i in ids if ids.count(i) > 1}
    by_suite: dict[str, int] = {}
    todo_ref, todo_pages, no_q = [], [], []

    for q in qs:
        by_suite[q.get("suite", "?")] = by_suite.get(q.get("suite", "?"), 0) + 1
        qid = q.get("id", "?")
        if not str(q.get("question", "")).strip():
            no_q.append(qid)
        ref = str(q.get("reference", ""))
        if "TODO" in ref or not ref.strip():
            todo_ref.append(qid)
        if q.get("suite") == "core":
            gp = q.get("gold_pages") or []
            if not gp or any(not g.get("pages") for g in gp):
                todo_pages.append(qid)

    say(f"[bold]{len(qs)} questions[/] · " +
        " · ".join(f"{k}={v}" for k, v in sorted(by_suite.items())))
    ok = True
    if dupes:
        say(f"[red]duplicate ids: {', '.join(sorted(dupes))}[/]"); ok = False
    if no_q:
        say(f"[red]no question text: {', '.join(no_q)}[/]"); ok = False
    if todo_ref:
        say(f"[yellow]reference still TODO ({len(todo_ref)}): "
            f"{', '.join(todo_ref)}[/]"); ok = False
    if todo_pages:
        say(f"[yellow]gold_pages missing ({len(todo_pages)}): "
            f"{', '.join(todo_pages)}[/]"); ok = False

    if os.path.exists(os.path.join(cfg.get("paths.processed"), "chunks.jsonl")):
        docs = {c.doc_id for c in load_chunks(cfg)}
        lower = {d.lower(): d for d in docs}
        used, bad, miscased = set(), set(), []
        for q in qs:
            for g in (q.get("gold_pages") or []):
                d = str(g.get("doc") or "")
                if d in docs:
                    used.add(d)
                elif d.lower() in lower:
                    used.add(lower[d.lower()])
                    miscased.append(f"{d} -> {lower[d.lower()]}")
                else:
                    bad.add(d)
        if bad:
            say(f"[red]gold_pages reference unknown doc_id(s): {', '.join(sorted(bad))}[/]")
            say(f"[dim]valid: {', '.join(sorted(docs))}[/]"); ok = False
        if miscased:
            say(f"[yellow]doc_id case differs from the manifest (matched anyway, "
                f"but fix it): {', '.join(sorted(set(miscased)))}[/]")

        unused = sorted(docs - used)
        if unused:
            say(f"[yellow]{len(unused)} document(s) are never a gold target: "
                f"{', '.join(unused)}[/]")
            say("[dim]Not fatal — unused documents work as distractors, which "
                "makes retrieval harder and the score more honest. But nothing "
                "measures whether they can be retrieved at all.[/]")

        core = [q for q in qs if q.get("suite") == "core"]
        multi = [q.get("id") for q in core if len(q.get("gold_pages") or []) > 1]
        say(f"[dim]core questions needing >1 document: {len(multi)}/{len(core)}"
            f"{' — ' + ', '.join(multi) if multi else ''}[/]")
        if core and len(multi) < 3:
            say("[yellow]Thin on genuine multi-document retrieval. Single-document "
                "questions are mostly solved by any retriever; the BM25-vs-hybrid "
                "difference shows up on questions that need two sources. Consider "
                "3-4 cross-quarter questions.[/]")

    if ok:
        say("\n[green]Eval set is complete.[/] Next: ticker eval --suite all "
            "--gates annotate,redact")
    else:
        say("\nFill the items above, then run `ticker evalset` again.")
        sys.exit(1)


def cmd_answers(args, cfg: Config) -> None:
    """Write reports/answers.txt for human grading.

    Refuses outright if the run contained generation errors. Grading a broken run
    is how a pipeline bug turns into a permanent, wrong number on a CV."""
    path = os.path.join(cfg.get("paths.reports"), "eval_runs",
                        f"{args.mode}_{args.gate}.jsonl")
    if not os.path.exists(path):
        sys.exit(f"No run at {path}. Run `ticker eval` first.")

    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    errs = [r for r in rows if r["output"].get("error")]
    if errs and not args.force:
        say(f"[red]{len(errs)} of {len(rows)} items failed to generate:[/]")
        for r in errs[:8]:
            say(f"[red]  {r['item']['id']:10} {str(r['output']['error'])[:100]}[/]")
        sys.exit("\nThis run is not gradeable. Fix and re-run `ticker eval`. "
                 "(--force to override, which you should not do.)")

    out = os.path.join(cfg.get("paths.reports"), "answers.txt")
    with open(out, "w", encoding="utf-8") as fh:
        for r in rows:
            it, op = r["item"], r["output"]
            fh.write("=" * 78 + "\n")
            fh.write(f"ID:     {it['id']}   [{it['suite']}"
                     f"{' · answerable' if it['answerable'] else ' · UNANSWERABLE'}]\n")
            fh.write(f"Q:      {it['query']}\n\n")
            fh.write(f"REF:    {(it['reference'] or '(none)').strip()}\n\n")
            fh.write(f"GOT:    {(op['text'] or '(nothing)').strip()}\n")
            if op.get("error"):
                fh.write(f"ERROR:  {op['error']}\n")
            fh.write(f"\nYOUR GRADE ({it['id']}): "
                     f"____  (CORRECT / PARTIAL / INCORRECT / REFUSED)\n\n")
    say(f"wrote {out} ({len(rows)} items)")
    say("[dim]Grade every item, then copy your labels into "
        "evalset/human_grades.yaml. Do not open judge_grades.yaml first.[/]")


def cmd_explain(args, cfg: Config) -> None:
    """Full verification trace for one evaluation item.

    Answers the only question that matters when a claim is redacted: was the
    figure genuinely absent from the excerpt the model cited, or did the verifier
    fail to recognise it? Prints every numeral extracted from the claim, every
    numeral found in the cited chunk, and the verdict for each — so the answer is
    read off the data instead of guessed at."""
    path = os.path.join(cfg.get("paths.reports"), "eval_runs",
                        f"{args.mode}_{args.gate}.jsonl")
    if not os.path.exists(path):
        sys.exit(f"No run at {path}. Run `ticker eval` first.")
    rows = [json.loads(l) for l in open(path, encoding="utf-8") if l.strip()]
    row = next((r for r in rows if r["item"]["id"] == args.item), None)
    if row is None:
        sys.exit(f"No item {args.item!r}. Ids: "
                 f"{', '.join(r['item']['id'] for r in rows)}")

    from .numerics import extract, summarise
    chunks = {c.chunk_id: c for c in load_chunks(cfg)}
    ans = row["output"]["meta"]["answer"]

    say(f"[bold]{args.item}[/]  {row['item']['query']}")
    say(f"[dim]reference:[/] {(row['item']['reference'] or '')[:300]}")
    say(f"[dim]status={ans['status']} gate={ans.get('gate_policy')} "
        f"retrieved={len(ans.get('retrieved', []))} chunks[/]\n")

    for label, key in (("RETURNED", "claims"), ("REDACTED", "dropped_claims")):
        for c in ans.get(key, []):
            colour = "green" if label == "RETURNED" else "red"
            say(f"[{colour}]{label}[/] verdict={c['verdict']} "
                f"quote={c['citation']['quote_status']} "
                f"({c['citation']['quote_score']})")
            say(f"  claim: {c['text'][:200]}")
            src = chunks.get(c["citation"]["chunk_id"])
            if src is None:
                say("  [red]cited chunk not found in the corpus[/]\n")
                continue
            say(f"  cited: [cyan]{c['citation']['chunk_id']}[/] {src.locator()}")
            say(f"  claim numerals : {summarise(extract(c['text'])) or '(none)'}")
            say(f"  source numerals: {summarise(extract(src.text))[:400] or '(none)'}")
            for d in c.get("ungrounded_detail", []):
                say(f"    [red]UNGROUNDED[/] {d.get('raw')} "
                    f"(value={d.get('value')}, kind={d.get('kind')})")
            for d in c.get("derivation_detail", []):
                say(f"    [yellow]derived[/] {d.get('raw')} = {d.get('relation')} "
                    f"of {', '.join(d.get('operands', []))}")
            if args.text:
                say(f"  [dim]{' '.join(src.text.split())[:700]}[/]")
            say("")

    if ans.get("status") == "refused":
        say(f"[yellow]refusal reason:[/] {ans.get('refusal_reason')}")


def cmd_version(args, cfg: Config) -> None:
    from . import build_info
    info = build_info()
    say(f"[bold]ticker {info['version']}[/]  build {info['build']}")
    say("\nresolved module paths:")
    for k, v in info["modules"].items():
        say(f"  {k:18} {v}")
    say(f"\nadaptive OpenAI negotiation present: "
        f"{'[green]yes[/]' if info['adaptive_openai'] else '[red]NO — stale client.py[/]'}")


def cmd_ping(args, cfg: Config) -> None:
    """One tiny structured call against each configured model.

    Worth its own command because a provider misconfiguration otherwise surfaces
    for the first time in the middle of `ticker eval`, after ingest and indexing,
    which is the most expensive possible place to discover it."""
    schema = {"type": "object",
              "properties": {"ok": {"type": "boolean"},
                             "note": {"type": "string"}},
              "required": ["ok", "note"]}
    from . import BUILD, __version__
    say(f"[dim]ticker {__version__} build {BUILD}[/]")
    gen = build_client(cfg, args.provider, "extractive")
    judge_c = build_judge_client(cfg, gen)

    targets = [("generation", gen, cfg.get("generation.model"))]
    if cfg.get("judge.model") != cfg.get("generation.model") or judge_c is not gen:
        targets.append(("judge", judge_c, cfg.get("judge.model")))

    failed = False
    for role, client, model in targets:
        say(f"\n[bold]{role}[/] · provider={client.provider} · model={model}")
        try:
            data = client.complete_json(
                "Reply using the tool. Set ok=true and note='pong'.",
                "ping", schema, model=model, stage=role, max_tokens=2000,
                use_cache=False)
            u = client.ledger.calls[-1]
            say(f"  [green]OK[/] -> {data} · {u.input_tokens}+{u.output_tokens} tok "
                f"· ${u.cost_usd:.6f} · {u.latency_ms:.0f}ms")
            if client.provider == "openai":
                st = client._openai_state
                say(f"  [dim]negotiated: {st['token_param']}, "
                    f"temperature={'sent' if st['send_temperature'] else 'dropped'}, "
                    f"reasoning_effort={st['reasoning_effort'] or 'model default'}, "
                    f"working budget {st['min_budget']}[/]")
            if model not in (cfg.get("prices") or {}):
                say(f"  [yellow]no price for {model} in config.yaml — the cost "
                    f"column in your report will read $0.00[/]")
        except Exception as e:                                  # noqa: BLE001
            failed = True
            say(f"  [red]FAILED[/] {e}")
    if failed:
        say("\n[red]Fix this before running `ticker eval`.[/] Check the model id "
            "with `ticker models`, and that the key for this provider is set.")
        sys.exit(1)
    say("\nProvider configuration is working.")


def cmd_stats(args, cfg: Config) -> None:
    chunks = load_chunks(cfg)
    docs = {}
    for c in chunks:
        d = docs.setdefault(c.doc_id, {"chunks": 0, "tokens": 0, "tables": 0,
                                       "company": c.company, "period": c.fiscal_period})
        d["chunks"] += 1
        d["tokens"] += c.n_tokens
        d["tables"] += (c.kind == "table")
    if _c:
        t = Table(title=f"corpus: {len(docs)} docs, {len(chunks)} chunks")
        for col in ("doc_id", "company", "period", "chunks", "tables",
                    "tokens", "tok/chunk"):
            t.add_column(col)
        for k, v in docs.items():
            avg = v["tokens"] // max(v["chunks"], 1)
            t.add_row(k, v["company"], v["period"], str(v["chunks"]),
                      str(v["tables"]), f"{v['tokens']:,}",
                      f"[yellow]{avg}[/]" if avg < 150 else str(avg))
        _c.print(t)
    else:
        for k, v in docs.items():
            print(k, v)


# --------------------------------------------------------------------------- #

def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="ticker",
                                 description="Earnings-call RAG analyst with verified citations")
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)

    sub.add_parser("ingest", help="parse PDFs into chunks")

    pi = sub.add_parser("index", help="build BM25 + dense indexes")
    pi.add_argument("--encoder", default=None, help="auto | st:<model> | tfidf-svd:<dim>")

    pa = sub.add_parser("ask", help="ask one question")
    pa.add_argument("question")
    pa.add_argument("--mode", default=None, choices=["bm25", "dense", "hybrid"])
    pa.add_argument("--top-k", type=int, default=None)
    pa.add_argument("--gate", default=None, choices=["strict", "redact", "annotate"])
    pa.add_argument("--json", action="store_true")
    pa.add_argument("--provider", default=None, choices=["anthropic", "openai", "mock"])
    pa.add_argument("--mock-mode", default="extractive",
                    choices=["extractive", "hallucinating"])

    pe = sub.add_parser("eval", help="run the evaluation suites")
    pe.add_argument("--suite", default="all",
                    choices=["all", "core", "refusal", "adversarial"])
    pe.add_argument("--mode", default="hybrid", choices=["bm25", "dense", "hybrid"])
    pe.add_argument("--gates", default="annotate,redact",
                    help="comma-separated gate policies to compare")
    pe.add_argument("--no-judge", action="store_true")
    pe.add_argument("--no-retrieval", action="store_true")
    pe.add_argument("--provider", default=None, choices=["anthropic", "openai", "mock"])
    pe.add_argument("--mock-mode", default="extractive",
                    choices=["extractive", "hallucinating"])

    pc = sub.add_parser("calibrate", help="judge vs human agreement")
    pc.add_argument("--dev-frac", type=float, default=0.5)

    sub.add_parser("report", help="render reports/REPORT.md")
    sub.add_parser("version", help="build stamp + resolved module paths")
    sub.add_parser("evalset", help="validate evalset/questions.yaml")

    pex = sub.add_parser("explain", help="verification trace for one eval item")
    pex.add_argument("item")
    pex.add_argument("--mode", default="hybrid")
    pex.add_argument("--gate", default="redact")
    pex.add_argument("--text", action="store_true", help="print the cited chunk")

    pans = sub.add_parser("answers", help="write reports/answers.txt for grading")
    pans.add_argument("--mode", default="hybrid")
    pans.add_argument("--gate", default="annotate")
    pans.add_argument("--force", action="store_true")

    pf = sub.add_parser("find", help="keyword search the corpus (to fill gold_pages)")
    pf.add_argument("text", nargs="+")
    pf.add_argument("--doc", default=None, help="restrict to a doc_id substring")
    pf.add_argument("--limit", type=int, default=8)
    sub.add_parser("stats", help="corpus summary")

    pm = sub.add_parser("models", help="list model ids your API key can see")
    pm.add_argument("--provider", default=None,
                    choices=["anthropic", "openai", "mock"])

    pp = sub.add_parser("ping", help="test that your provider + models actually work")
    pp.add_argument("--provider", default=None,
                    choices=["anthropic", "openai", "mock"])

    pd = sub.add_parser("demo", help="scripted walkthrough")
    pd.add_argument("--questions", nargs="*", default=None)
    pd.add_argument("--provider", default=None, choices=["anthropic", "openai", "mock"])
    pd.add_argument("--mock-mode", default="extractive",
                    choices=["extractive", "hallucinating"])

    args = ap.parse_args(argv)
    cfg = Config.load(args.config)
    {"ingest": cmd_ingest, "index": cmd_index, "ask": cmd_ask, "eval": cmd_eval,
     "calibrate": cmd_calibrate, "report": cmd_report, "demo": cmd_demo,
     "stats": cmd_stats, "models": cmd_models,
     "ping": cmd_ping, "version": cmd_version, "find": cmd_find,
     "evalset": cmd_evalset, "answers": cmd_answers,
     "explain": cmd_explain}[args.cmd](args, cfg)


if __name__ == "__main__":
    main()
