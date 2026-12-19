"""Region -> reconstructed table grid -> text a retriever and a verifier can use.

The interview point in this file
-------------------------------
A citation proves a passage exists. Number grounding proves a figure appears in
the cited passage. Neither proves the figure answers the question that was
asked, and in a ten-year financial highlights table there are ten figures per
row that all look equally plausible. The defence has to be built at ingest: a
cell is only safe to retrieve if it travels with *both* its row label and its
column header.

So every table is emitted twice:

* as a markdown grid, which preserves the whole structure for a reader; and
* as one **keyed line per row** —

      Book Value Per Share (Rs) - US$: 7.0; FY 2025-26: 668.0; FY 2024-25: 623.1; ...

  which puts label, period and value inside a single contiguous string. That
  string is what BM25 scores, what the generator reads, and what the number
  verifier checks against. A wrong-column answer now requires the model to
  ignore a period label sitting four characters from the number, rather than
  merely picking the first figure on a line of ten bare numbers.

Columns are found by projection, not by pdfplumber's `text` strategy. The text
strategy splits on per-line whitespace and will happily cut a column boundary
through the middle of `2023-24 2022-23`, producing `2023-24 2` and `022-23`.
Projecting word extents across every row and cutting only where *no* row has ink
cannot do that: a column separator has to be empty for the whole table.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from .layout import Region, group_lines, line_height

# --- tunables --------------------------------------------------------------
SEP_MIN_WIDTH = 0.006      # column separator width, fraction of region width
SEP_TOLERANCE = 0.10       # share of rows allowed to bleed across a separator
MAX_CAPTION_LINES = 3      # leading full-width lines to skip when finding columns
MIN_ROWS = 3
MIN_COLS = 2
MIN_NUMERIC_SHARE = 0.35   # of filled body cells outside the label column

# Separator between a column header and its value in the keyed lines.
#
# NOT a colon. `numerics.extract()` reads `26: 4.60` as the ratio 26:4.60 = 5.652
# — the same rule that correctly parses a debt-to-equity figure of `0.41:1`. So
# `FY 2025-26: 4.60%` silently destroyed the percent numeral, and every keyed
# line handed the verifier a ratio where a percentage should have been. That is
# how a rewrite meant to help grounding ended up raising the ungrounded rate.
#
# Anything that cannot start a ratio works; `=` reads cleanly and round-trips.
# `tools/check_numerals.py` is the regression guard: every value emitted here
# must survive extract() with the kind it had in the source.
KEY_SEP = "="
ROW_MERGE_GAP = 1.6        # wrapped label line: gap <= this * line height

_UNIT_NOTE = re.compile(
    r"\(\s*(?:\u20b9|Rs\.?|INR|US\$|\$)?\s*in\s+"
    r"(?:crore|crores|lakh|lakhs|million|mn|billion|bn|MMT)\s*\)",
    re.IGNORECASE)

# A period label ("FY 2025-26", "Q3FY26", "31st March, 2026") contains digits but
# is not a quantity. Treating it as one is how "12.4% growth in Q4 FY26" got
# marked a hallucination in an earlier build; the same distinction matters here,
# because a header row is exactly a row whose every cell is a period.
_PERIOD = re.compile(
    r"^(?:fy|q[1-4]|h[12])?\s*'?\d{2,4}(?:\s*[-–/]\s*\d{2,4})?$|"
    r"^(?:q[1-4]|h[12])\s*fy\s*'?\d{2,4}$|"
    r"^fy\s*\d{4}\s*[-–]\s*\d{2,4}$|"
    r"^\d{1,2}(?:st|nd|rd|th)?\s+\w+,?\s+\d{4}$|"
    r"^(?:as\s+at|as\s+on)\b.*$",
    re.IGNORECASE,
)
_VALUE = re.compile(
    r"^[\(\[]?\s*[-–+]?\s*(?:rs\.?|inr|us\$|\$|₹)?\s*"
    r"\d[\d,]*(?:\.\d+)?\s*"
    r"(?:%|bps|x|cr|crore|mn|bn|lakh|mmt|:\s*1)?\s*[\)\]]?$",
    re.IGNORECASE,
)


def is_period(s: str) -> bool:
    s = s.strip()
    if not s:
        return False
    return bool(_PERIOD.match(s))


def is_value(s: str) -> bool:
    s = s.strip().rstrip("*#^~")
    if not s or is_period(s):
        return False
    if s in {"-", "–", "—"}:
        return True          # an explicit nil is a value, not an empty cell
    return bool(_VALUE.match(s)) and any(c.isdigit() for c in s)


@dataclass
class Grid:
    header: list[str]
    rows: list[list[str]]
    caption: str = ""
    n_cols: int = 0
    spans: list[tuple[float, float]] = field(default_factory=list)


# --------------------------------------------------------------------------- #
# column discovery
# --------------------------------------------------------------------------- #

def _column_spans(lines: list[list[dict]], x0: float, x1: float
                  ) -> list[tuple[float, float]]:
    """Vertical projection over rows; cut only where nearly every row is empty."""
    width = x1 - x0
    if width <= 0 or not lines:
        return []
    nbins = 600
    step = width / nbins
    cover = [0] * nbins
    for ln in lines:
        marked = set()
        for w in ln:
            a = int((w["x0"] - x0) / step)
            b = int((w["x1"] - x0) / step)
            for k in range(max(0, a), min(nbins - 1, b) + 1):
                marked.add(k)
        for k in marked:
            cover[k] += 1

    allow = max(0, int(SEP_TOLERANCE * len(lines)))
    min_bins = max(2, int(SEP_MIN_WIDTH * nbins))

    seps: list[tuple[int, int]] = []
    run = None
    for k in range(nbins):
        if cover[k] <= allow:
            run = k if run is None else run
        else:
            if run is not None and k - run >= min_bins:
                seps.append((run, k - 1))
            run = None
    if run is not None and nbins - run >= min_bins:
        seps.append((run, nbins - 1))

    edges = [x0]
    for a, b in seps:
        mid = x0 + 0.5 * (a + b + 1) * step
        if mid - edges[-1] > 2 * step:
            edges.append(mid)
    if x1 - edges[-1] > 2 * step:
        edges.append(x1)
    else:
        edges[-1] = x1

    spans = [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]
    return [s for s in spans if s[1] > s[0]]


def _cells(line: list[dict], spans: list[tuple[float, float]]) -> list[str]:
    out = [[] for _ in spans]
    for w in line:
        c = 0.5 * (w["x0"] + w["x1"])
        idx = 0
        for i, (a, b) in enumerate(spans):
            if a <= c < b:
                idx = i
                break
        else:
            idx = len(spans) - 1 if c >= spans[-1][0] else 0
        out[idx].append(w["text"])
    return [" ".join(p).strip() for p in out]


# --------------------------------------------------------------------------- #
# grid construction
# --------------------------------------------------------------------------- #

def build_grid(region: Region, caption: str = "") -> Grid | None:
    all_lines = group_lines(region.words)
    if len(all_lines) < MIN_ROWS:
        return None

    # A table usually arrives with its own title and units line glued on top —
    # "CONSOLIDATED HIGHLIGHTS", "(Rs in crore)". Those run the full measure, so
    # they cover every column gutter and the projection finds no columns at all.
    # Peel them off one at a time and let the rest of the table speak. Anything
    # peeled becomes the caption, which is where it belonged anyway.
    lines, spans, skipped = all_lines, [], 0
    for skip in range(MAX_CAPTION_LINES + 1):
        cand = all_lines[skip:]
        if len(cand) < MIN_ROWS:
            break
        s2 = _column_spans(cand, min(w["x0"] for ln in cand for w in ln),
                           max(w["x1"] for ln in cand for w in ln))
        if len(s2) >= MIN_COLS:
            lines, spans, skipped = cand, s2, skip
            break
    if len(spans) < MIN_COLS:
        return None
    if skipped:
        head = " ".join(" ".join(w["text"] for w in ln) for ln in all_lines[:skipped])
        caption = (caption + " " + head).strip() if caption else head

    lh = line_height(region.words)
    raw: list[tuple[list[str], float]] = []
    for ln in lines:
        raw.append((_cells(ln, spans), min(w["top"] for w in ln)))

    # A wrapped row label ("(Revenue)" under "Value of Sales and Services") is a
    # row with no values sitting tight under a row that has them. Merge it up.
    # The gap test is what makes this safe: a genuine section header ("Key
    # Ratios") sits on its own with normal row spacing and is left alone.
    merged: list[list[str]] = []
    prev_top = None
    for cells, top in raw:
        has_val = any(is_value(c) for c in cells[1:])
        label_only = (not has_val) and any(cells[:1]) and not any(cells[1:])
        if (merged and label_only and prev_top is not None
                and (top - prev_top) <= ROW_MERGE_GAP * lh
                and any(is_value(c) for c in merged[-1][1:])):
            merged[-1][0] = (merged[-1][0] + " " + cells[0]).strip()
        else:
            merged.append(list(cells))
        prev_top = top

    # Header = the leading rows that contain no values. Multi-line headers
    # ("US$" / "Million", "FY" / "2025-26") are stacked per column.
    header_rows: list[list[str]] = []
    body: list[list[str]] = []
    for cells in merged:
        if not body and not any(is_value(c) for c in cells):
            header_rows.append(cells)
        else:
            body.append(cells)

    if len(body) < MIN_ROWS:
        return None

    n = len(spans)
    header = []
    for i in range(n):
        parts = [r[i] for r in header_rows if i < len(r) and r[i]]
        h = " ".join(parts).strip()
        # A units note ("(Rs in crore)") is often set right-aligned above the
        # last column and lands inside its header. It belongs to the whole
        # table, so lift it into the caption rather than let it ride along on
        # every value in one column.
        m = _UNIT_NOTE.search(h)
        if m:
            note = m.group(0)
            h = _UNIT_NOTE.sub("", h).strip()
            if note.lower() not in caption.lower():
                caption = (caption + " " + note).strip()
        header.append(h)

    filled = [c for r in body for c in r[1:] if c]
    if not filled:
        return None
    numeric_share = sum(1 for c in filled if is_value(c)) / len(filled)
    if numeric_share < MIN_NUMERIC_SHARE:
        return None

    return Grid(header=header, rows=body, caption=caption, n_cols=n, spans=spans)


def looks_like_table(region: Region) -> bool:
    return build_grid(region) is not None


# --------------------------------------------------------------------------- #
# re-agglomerating table rows
# --------------------------------------------------------------------------- #
# The XY-cut splits on whitespace, and a financial table is mostly whitespace:
# its rows are leaded further apart than body text, so each row comes back as
# its own region and the grid builder never sees a table at all. Rather than
# weaken the cut — which would start merging genuine paragraphs — put the rows
# back together afterwards, and let `build_grid` arbitrate. A run of regions is
# only accepted as a table if projecting their words finds real column
# separators and the cells outside the label column are mostly numeric, so a
# stack of ordinary paragraphs cannot be promoted by accident.

ROW_X_OVERLAP = 0.55       # share of the wider region's width that must overlap
ROW_MAX_LINES = 4          # a candidate row is a few lines, not a paragraph
ROW_MAX_GAP = 3.5          # vertical gap between rows, in line heights


def _x_overlap(a: Region, b: Region) -> float:
    lo, hi = max(a.x0, b.x0), min(a.x1, b.x1)
    span = max(a.x1 - a.x0, b.x1 - b.x0, 1.0)
    return max(0.0, hi - lo) / span


def _merge(regions: list[Region]) -> Region:
    words = [w for r in regions for w in r.words]
    return Region(
        x0=min(r.x0 for r in regions), top=min(r.top for r in regions),
        x1=max(r.x1 for r in regions), bottom=max(r.bottom for r in regions),
        words=words, path=regions[0].path, half=regions[0].half, kind="table",
    )


def merge_table_rows(regions: list[Region]) -> list[Region]:
    """Rebuild table regions from the row-per-region output of the XY-cut."""
    out: list[Region] = []
    i = 0
    n = len(regions)
    while i < n:
        run = [regions[i]]
        j = i + 1
        while j < n:
            prev, cur = run[-1], regions[j]
            if cur.half != prev.half:
                break
            if len(group_lines(cur.words)) > ROW_MAX_LINES:
                break
            if _x_overlap(prev, cur) < ROW_X_OVERLAP:
                break
            lh = line_height(prev.words) or 10.0
            if cur.top - prev.bottom > ROW_MAX_GAP * lh:
                break
            if cur.top < prev.top:          # not vertically stacked
                break
            run.append(cur)
            j += 1

        merged = None
        end = len(run)
        while end >= MIN_ROWS:
            cand = _merge(run[:end])
            if build_grid(cand) is not None:
                merged = cand
                break
            end -= 1

        if merged is not None:
            out.append(merged)
            i += end
        else:
            out.append(regions[i])
            i += 1
    return out


# --------------------------------------------------------------------------- #
# rendering
# --------------------------------------------------------------------------- #

def _label_of(row: list[str], header: list[str]) -> tuple[str, int]:
    """Row label = every leading cell before the first value cell.

    Handles the grouped-label shape used by bank ratio tables, where a merged
    first column ('Profitability') sits beside the real label ('Cost of Funds').
    """
    parts = []
    i = 0
    while i < len(row) and not is_value(row[i]):
        if row[i]:
            parts.append(row[i])
        i += 1
        if i >= len(row):
            break
    return " ".join(parts).strip(), i


def to_markdown(g: Grid) -> str:
    head = [h or " " for h in g.header]
    out = ["| " + " | ".join(head) + " |",
           "| " + " | ".join("---" for _ in head) + " |"]
    for r in g.rows:
        cells = [(c or "") for c in r] + [""] * (g.n_cols - len(r))
        out.append("| " + " | ".join(cells[:g.n_cols]) + " |")
    return "\n".join(out)


def to_keyed_lines(g: Grid) -> str:
    """One line per row, every value carrying its own column header.

    This is the representation that makes a wrong-column read hard rather than
    natural. Compare what the old pipeline emitted for the same row:

        Book Value Per Share (I)* 623.1 1,172.7 1,058.0 1,152.1 ...

    where 623.1 is FY 2024-25 and the current year is missing entirely.
    """
    out = []
    for r in g.rows:
        label, start = _label_of(r, g.header)
        if not label:
            continue
        pairs = []
        for i in range(start, min(len(r), g.n_cols)):
            val = (r[i] or "").strip()
            if not val:
                continue
            key = (g.header[i] or "").strip()
            pairs.append(f"{key} {KEY_SEP} {val}" if key else val)
        if pairs:
            out.append(f"{label} - " + "; ".join(pairs))
    return "\n".join(out)


CHARS_PER_TOKEN = 4.0


def _est_tokens(text: str) -> int:
    return max(1, int(len(text) / CHARS_PER_TOKEN))


def render(g: Grid) -> str:
    parts = []
    if g.caption:
        parts.append(g.caption.strip())
    parts.append(to_markdown(g))
    keyed = to_keyed_lines(g)
    if keyed:
        parts.append("")
        parts.append(keyed)
    return "\n".join(parts)


def render_parts(g: Grid, max_tokens: int = 650) -> list[str]:
    """Render a table, split by rows if it will not fit one chunk.

    A ten-year highlights table with period-keyed lines is large — the Reliance
    Key Indicators block estimates at roughly 1,400 tokens against a 700-token
    ceiling. The chunker emits a table block whole, so an oversized table either
    blows the budget or gets truncated mid-row, and a truncated row is a row
    whose later year-columns have silently vanished.

    Splitting happens here, on the grid, rather than on the rendered string, so
    the header can be repeated on every part and each markdown row still travels
    with its own keyed line. A part is never emitted without the column headers
    that give its numbers meaning.
    """
    whole = render(g)
    if _est_tokens(whole) <= max_tokens:
        return [whole]

    parts: list[str] = []
    batch: list[list[str]] = []

    def flush(n_part: int) -> None:
        if not batch:
            return
        sub = Grid(header=g.header, rows=list(batch),
                   caption=(f"{g.caption} (part {n_part})" if g.caption
                            else f"(part {n_part})"),
                   n_cols=g.n_cols, spans=g.spans)
        parts.append(render(sub))
        batch.clear()

    # Cost of the fixed overhead every part has to carry: caption + header row.
    overhead = _est_tokens((g.caption or "") + to_markdown(
        Grid(header=g.header, rows=[], n_cols=g.n_cols)))
    budget = max(120, max_tokens - overhead)

    running = 0
    for row in g.rows:
        one = Grid(header=g.header, rows=[row], n_cols=g.n_cols)
        cost = _est_tokens(to_markdown(one)) + _est_tokens(to_keyed_lines(one))
        if batch and running + cost > budget:
            flush(len(parts) + 1)
            running = 0
        batch.append(row)
        running += cost
    flush(len(parts) + 1)
    return parts or [whole]
