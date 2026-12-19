"""PDF -> Blocks.

Rewritten around page *geometry* rather than `page.extract_text()`.

What changed and why
--------------------
The previous version made two assumptions that hold for a plain single-column
document and fail silently everywhere else:

1. that reading left-to-right across the full page width yields reading order;
2. that `find_tables()` finds tables.

Both are false for design-led Indian annual reports. Reliance's MD&A ships as A3
landscape spreads, three prose columns per printed page, and its ten-year
highlights table is ruled only around the current-year columns — so the default
detector returned a 70pt sliver holding `US$ Million` and `FY 2025-26` with no
row labels, and dropped the other nine year-columns into the prose stream, where
each row label came to rest against the *prior* year's figure:

    Book Value Per Share (I)* 623.1 1,172.7 1,058.0 ...

623.1 is FY 2024-25. The correct FY 2025-26 figure, 668.0, was in the sliver with
nothing to identify it. A model answering 623.1 from that input is not
hallucinating; it is reading what it was given. Fixing the eval starts here.

The new pipeline: split spreads, recursive XY-cut into reading-order regions
(`layout.py`), reconstruct any table region by projecting word extents across
rows (`tables.py`), and emit each table twice — as a markdown grid and as one
period-keyed line per row, so no number is ever separated from its column header.

Retained from the previous version, because both were right:
* tables are excluded from the prose stream, so no figure appears twice in two
  shapes;
* pages with no text layer are reported rather than silently emitted as empty,
  so a scanned document cannot quietly shrink the corpus.
"""

from __future__ import annotations

import re
import warnings
from dataclasses import dataclass

from ..models import Block, DocMeta
from .layout import Region, page_regions, region_text, group_lines, line_height
from .tables import build_grid, merge_table_rows, render_parts

warnings.filterwarnings("ignore", message=".*CropBox.*")


def _is_table(region) -> bool:
    return build_grid(region) is not None


@dataclass
class ParseReport:
    doc_id: str
    pages: int
    blocks: int
    tables: int
    empty_pages: list[int]
    chars: int
    spreads: int = 0        # pages split into two printed pages
    columns_max: int = 1    # widest column count seen on any band

    @property
    def needs_ocr(self) -> bool:
        return len(self.empty_pages) > max(1, self.pages * 0.2)


# --------------------------------------------------------------------------- #
# currency glyph repair
# --------------------------------------------------------------------------- #
# Several annual-report fonts map the rupee sign to a private-use slot that
# extracts as a stray capital: "H 11,75,919 crore", "(C in Crore)", "(I)*",
# "K3,000 crore". Left alone this costs twice — the reader loses the unit, and
# the numerics parser loses the currency it keys scale detection off.
#
# The repair is deliberately narrow. It only runs on documents that contain no
# real rupee sign anywhere (so a correctly-encoded PDF is never touched), and
# only rewrites a lone capital that is either glued to a number or sits inside a
# unit phrase. A capital "I" in ordinary prose is left exactly where it is.

_GLYPHS = "HCIJKR"
_RE_UNIT = re.compile(rf"\(([{_GLYPHS}])\s+(in\s+(?:Crore|crore|Lakh|lakh|Million|million|Bn|bn))")
_RE_NUM = re.compile(rf"(?<![A-Za-z0-9])([{_GLYPHS}])\s?(?=\d[\d,]*(?:\.\d+)?)")
_RE_PAREN = re.compile(rf"\(([{_GLYPHS}])\)")
_TELLTALE = re.compile(
    rf"\([{_GLYPHS}]\s+in\s+(?:Crore|crore)|(?<![A-Za-z0-9])[{_GLYPHS}]\s?\d[\d,]{{4,}}"
)


def detect_currency_glyphs(sample: str) -> set[str]:
    """Which capitals stand in for the rupee sign in *this* document.

    Decided once per document, from the whole text, rather than per block. A
    block containing only `Book Value Per Share (I)*` carries no evidence on its
    own; the evidence sits elsewhere in the document, in `I 1,00,000 crore`.
    Deciding per block therefore stripped the unit from exactly the places it
    matters most — table headers and per-share rows.

    A document that already contains a real rupee sign is left untouched, and a
    letter needs several sightings before it is convicted, so an ordinary
    capital "I" in prose is never rewritten.
    """
    if "\u20b9" in sample:
        return set()
    found = set()
    for g in _GLYPHS:
        hits = len(re.findall(rf"\({g}\s+in\s+(?:Crore|crore|Lakh|lakh)", sample))
        hits += len(re.findall(rf"(?<![A-Za-z0-9]){g}\s?\d[\d,]{{4,}}", sample))
        if hits >= 3:
            found.add(g)
    return found


def repair_currency_glyphs(text: str, glyphs: set[str] | None = None) -> str:
    if glyphs is None:
        glyphs = detect_currency_glyphs(text)
    if not glyphs:
        return text
    cls = "".join(sorted(glyphs))
    text = re.sub(rf"\(([{cls}])\s+(in\s+(?:Crore|crore|Lakh|lakh|Million|million))",
                  "(\u20b9 " + r"\2", text)
    text = re.sub(rf"(?<![A-Za-z0-9])([{cls}])\s?(?=\d[\d,]*(?:\.\d+)?)", "\u20b9", text)
    text = re.sub(rf"\(([{cls}])\)", "(\u20b9)", text)
    return text


# --------------------------------------------------------------------------- #
# prose assembly
# --------------------------------------------------------------------------- #

def _split_paragraphs(text: str) -> list[str]:
    """Reassemble sentences that PDF line wrapping broke apart.

    The previous rule started a new paragraph at any newline followed by a
    capital. That is wrong roughly once per page, because a wrapped sentence
    often breaks before a proper noun or a month:

        CASA ratio at 31st
        December was at 41.3%.

    Splitting there strands the label in one chunk and the figure in the next,
    which is a retrieval failure and a grounding failure at the same time — the
    chunk that answers the question no longer contains the number. A newline is
    now only a paragraph break when the preceding line actually *ended*.
    """
    text = re.sub(r"[ \t]+", " ", text)
    # Rejoin words hyphenated across a line break.
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    parts = re.split(r"\n\s*\n|(?<=[.!?:\"'\)\u2022])\n(?=[A-Z\"'\u2022])", text)
    out = []
    for p in parts:
        # Any newline left inside a paragraph was line wrapping, not structure.
        p = re.sub(r"\s*\n\s*", " ", p).strip()
        if p:
            out.append(p)
    return out


def _is_caption(region: Region) -> bool:
    """Short line above a table carrying its units or title."""
    lines = group_lines(region.words)
    if len(lines) > 3:
        return False
    txt = region_text(region)
    if len(txt) > 180:
        return False
    return bool(re.search(r"\(.*(?:in\s+(?:Crore|crore|Lakh|lakh|MMT|million))|"
                          r"^[A-Z][\w &/'\-]{2,60}$", txt, re.MULTILINE))


_ENDS_NUMERIC = re.compile(r"[\d%)](?:\s*(?:%|bps|crore|cr|mn|bn))?\s*$", re.IGNORECASE)


def _tabular_looking(raw: str) -> bool:
    lines = [l for l in raw.split("\n") if l.strip()]
    if len(lines) < 3:
        return False
    numeric_end = sum(1 for l in lines if _ENDS_NUMERIC.search(l))
    return numeric_end / len(lines) >= 0.5


def _page_furniture(text: str) -> bool:
    """Running heads and folios repeat on every page and answer nothing."""
    t = text.strip()
    if len(t) <= 3 and t.isdigit():
        return True
    return bool(re.fullmatch(
        r"(?:page\s*\|?\s*\d+|\d+\s*\|?\s*page|this is a public document\.?|"
        r"integrated annual report\s*[\d\-–]*|\d{1,4})",
        t, re.IGNORECASE))


# --------------------------------------------------------------------------- #
# main entry
# --------------------------------------------------------------------------- #

def parse_pdf(meta: DocMeta, max_table_tokens: int = 650
              ) -> tuple[list[Block], ParseReport]:
    """`max_table_tokens` should track chunking.max_tokens in config.yaml;
    a table block is emitted whole by the chunker, so a table larger than
    that ceiling has to be split here or it gets truncated there."""
    import pdfplumber

    blocks: list[Block] = []
    empty_pages: list[int] = []
    n_tables = 0
    n_spreads = 0
    max_cols = 1
    chars = 0

    with pdfplumber.open(meta.path) as pdf:
        n_pages = len(pdf.pages)
        # One cheap pass to decide the document's currency glyph, so that a
        # table header can be repaired using evidence found ten pages away.
        sample = []
        for page in pdf.pages[:12]:
            try:
                sample.append(page.extract_text() or "")
            except Exception:
                pass
        glyphs = detect_currency_glyphs("\n".join(sample))
        for pno, page in enumerate(pdf.pages, start=1):
            try:
                regions = merge_table_rows(
                    page_regions(page, table_probe=_is_table))
            except Exception:
                regions = []

            if not regions:
                empty_pages.append(pno)
                continue

            if any(r.half for r in regions):
                n_spreads += 1
            for r in regions:
                if len(r.path) >= 2:
                    max_cols = max(max_cols, r.path[-1] % 100 + 1)

            order = 0
            pending_caption = ""
            emitted = 0

            for r in regions:
                grid = build_grid(r, caption=pending_caption)
                if grid is not None:
                    for part in render_parts(grid, max_table_tokens):
                        text = repair_currency_glyphs(part, glyphs)
                        blocks.append(Block(meta.doc_id, pno, order, "table", text))
                        order += 1
                        emitted += 1
                        n_tables += 1
                        chars += len(text)
                    pending_caption = ""
                    continue

                raw = region_text(r)
                if _is_caption(r):
                    pending_caption = raw
                    # A caption is still text: if no table follows it, the next
                    # region flushes it back into the prose stream below.
                    continue

                if pending_caption:
                    raw = pending_caption + "\n" + raw
                    pending_caption = ""

                raw = repair_currency_glyphs(raw, glyphs)

                # Safety net. If a region reads like a table but could not be
                # proved to be one, keep its line breaks. Flattening them would
                # run every row of a near-miss table into a single line of
                # unlabelled figures — the exact shape this rewrite exists to
                # remove. Under-confidence here costs a slightly ugly block;
                # over-confidence costs a wrong number in an answer.
                if _tabular_looking(raw):
                    blocks.append(Block(meta.doc_id, pno, order, "table", raw))
                    order += 1
                    emitted += 1
                    chars += len(raw)
                    continue

                for para in _split_paragraphs(raw):
                    if len(para) < 3 or _page_furniture(para):
                        continue
                    blocks.append(Block(meta.doc_id, pno, order, "paragraph",
                                        para))
                    order += 1
                    emitted += 1
                    chars += len(para)

            if pending_caption:
                para = repair_currency_glyphs(pending_caption, glyphs).strip()
                if len(para) >= 3 and not _page_furniture(para):
                    blocks.append(Block(meta.doc_id, pno, order, "paragraph",
                                        para, section=None))
                    emitted += 1
                    chars += len(para)

            if emitted == 0:
                empty_pages.append(pno)

    return blocks, ParseReport(meta.doc_id, n_pages, len(blocks), n_tables,
                               empty_pages, chars, spreads=n_spreads,
                               columns_max=max_cols)
