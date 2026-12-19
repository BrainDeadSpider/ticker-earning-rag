import json, sys, warnings
warnings.filterwarnings("ignore")
from ticker.models import DocMeta
from ticker.ingest.pdf_parse import parse_pdf

if len(sys.argv) < 4:
    print("usage: python tools/dump_blocks.py <pdf> <doc_id> <out.json>")
    raise SystemExit(2)
path, doc_id, out = sys.argv[1], sys.argv[2], sys.argv[3]
meta = DocMeta(doc_id=doc_id, company="", ticker="", doc_type="annual_report_mdna",
               fiscal_period="FY26", period_end="2026-03-31", source_url="", path=path)
blocks, rep = parse_pdf(meta)
extra = {k: getattr(rep, k) for k in ("spreads", "columns_max") if hasattr(rep, k)}
json.dump({
    "report": {"pages": rep.pages, "blocks": rep.blocks, "tables": rep.tables,
               "chars": rep.chars, "empty_pages": rep.empty_pages, **extra},
    "blocks": [{"page": b.page, "order": b.order, "kind": b.kind, "text": b.text}
               for b in blocks],
}, open(out, "w", encoding="utf-8"), ensure_ascii=False)
print(f"{doc_id}: pages={rep.pages} blocks={rep.blocks} tables={rep.tables} chars={rep.chars} {extra}")
