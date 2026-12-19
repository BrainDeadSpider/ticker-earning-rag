"""Page geometry: spread splitting, column detection, reading order.

Why this module exists
----------------------
`page.extract_text()` reads left-to-right across the full page width. That is
correct for a single-column page and catastrophic for anything else, and the
failure is silent: you get fluent-looking text that is three different sentences
interleaved mid-clause.

Three distinct geometry failures show up in Indian annual reports, and they
compound:

1. **Two-page spreads.** Design-led annual reports are laid out as A3 landscape
   spreads: one PDF page holds two printed pages. Reading across the spine
   splices the left page's table rows into the right page's prose.

2. **Multi-column prose.** MD&A body text is typically three columns per printed
   page, so a spread is six columns wide. Read straight across, every line is a
   fragment of three unrelated sentences.

3. **Ruling lines that cover only part of a table.** `find_tables()` with the
   default `lines` strategy finds ruled regions. In the Reliance 10-year
   highlights table only the current-year columns are ruled, so the detector
   returns a 70pt-wide sliver holding `US$ Million` and `FY 2025-26` with no row
   labels, and the remaining nine year-columns fall through into the prose
   stream — where the row label lands next to the *prior* year's number.

That third one is not a cosmetic problem. It is why the model reported book
value per share as 623.1 (FY 2024-25) instead of 668.0 (FY 2025-26): the
extractor handed it `Book Value Per Share (I)* 623.1 1,172.7 ...`. The model read
its input correctly. The input was wrong.

Approach: recursive XY-cut. Split into horizontal bands on whitespace, then
split each band into columns on vertical whitespace, then recurse. Full-width
headings and full-width tables end up in their own bands and are never sliced,
because the vertical cut is only attempted *within* a band.

Do-no-harm guard
----------------
Earnings-call transcripts put the speaker name in a narrow left column and the
speech in a wide right column. Splitting those into two "columns" would file
every speaker label as a separate region and destroy attribution. `MIN_COL_SHARE`
stops that: a candidate column holding a small share of the band's words is not
a column, it is a margin label, and the band is left as a single flow.
"""

from __future__ import annotations

from dataclasses import dataclass, field

# --- tunables --------------------------------------------------------------
# All expressed as fractions of page width/height so they carry across A4
# portrait, A3 landscape spreads and US Letter without a per-document config.

SPREAD_RATIO = 1.25        # width/height above this: candidate two-page spread
SPREAD_CENTRE = (0.40, 0.60)  # the spine gutter must fall in this band
SPREAD_MIN_GUTTER = 0.015  # spine gutter width, as a fraction of page width
SPREAD_MIN_SPAN = 0.55     # gutter must be empty over this share of text height

COL_MIN_GUTTER = 0.012     # inter-column gutter, fraction of page width
BAND_MIN_GAP = 1.35        # vertical gap >= this * median line height splits bands
MIN_COL_SHARE = 0.18       # a column holding less than this share of the band's
                           # words is a margin label, not a column
MIN_COL_WORDS = 6
MAX_DEPTH = 4
LINE_TOL = 0.55            # same line if baselines differ by < this * line height


@dataclass
class Region:
    """A leaf of the XY-cut: one column of one band, in reading order."""
    x0: float
    top: float
    x1: float
    bottom: float
    words: list[dict]
    path: tuple[int, ...] = ()        # (band, col, band, col, ...) — reading order
    half: str = ""                    # "L" / "R" on a spread, "" otherwise
    kind: str = "prose"               # set later by the table detector

    @property
    def bbox(self) -> tuple[float, float, float, float]:
        return (self.x0, self.top, self.x1, self.bottom)

    @property
    def n_words(self) -> int:
        return len(self.words)


# --------------------------------------------------------------------------- #
# primitives
# --------------------------------------------------------------------------- #

def _median(xs: list[float]) -> float:
    if not xs:
        return 0.0
    s = sorted(xs)
    n = len(s)
    return s[n // 2] if n % 2 else 0.5 * (s[n // 2 - 1] + s[n // 2])


def line_height(words: list[dict]) -> float:
    hs = [w["bottom"] - w["top"] for w in words if w["bottom"] > w["top"]]
    return _median(hs) or 10.0


def group_lines(words: list[dict], tol: float | None = None) -> list[list[dict]]:
    """Group words into visual lines, each sorted left to right."""
    if not words:
        return []
    tol = tol if tol is not None else LINE_TOL * line_height(words)
    ws = sorted(words, key=lambda w: (w["top"], w["x0"]))
    lines: list[list[dict]] = [[ws[0]]]
    ref = ws[0]["top"]
    for w in ws[1:]:
        if abs(w["top"] - ref) <= tol:
            lines[-1].append(w)
        else:
            lines.append([w])
            ref = w["top"]
    for ln in lines:
        ln.sort(key=lambda w: w["x0"])
    return lines


def _gaps(intervals: list[tuple[float, float]], lo: float, hi: float,
          min_gap: float) -> list[tuple[float, float]]:
    """Maximal uncovered runs of [lo, hi] wider than min_gap."""
    if not intervals:
        return []
    merged: list[list[float]] = []
    for a, b in sorted(intervals):
        if merged and a <= merged[-1][1]:
            merged[-1][1] = max(merged[-1][1], b)
        else:
            merged.append([a, b])
    out = []
    cur = lo
    for a, b in merged:
        if a - cur >= min_gap:
            out.append((cur, a))
        cur = max(cur, b)
    if hi - cur >= min_gap:
        out.append((cur, hi))
    return out


# --------------------------------------------------------------------------- #
# 1. spread splitting
# --------------------------------------------------------------------------- #

def split_spread(words: list[dict], width: float, height: float
                 ) -> list[tuple[str, list[dict]]]:
    """Split a two-page spread into left and right printed pages.

    Returns [("", words)] when the page is not a spread, so the caller has one
    code path. Detection is geometric, never by filename: a page qualifies only
    if it is landscape *and* has a genuinely empty vertical band near the middle
    running down most of the text height. A landscape page with a full-width
    photo across the spine will not qualify, and should not — there is nothing
    to split.
    """
    if not words or width <= 0 or height <= 0:
        return [("", words)]
    if width / height < SPREAD_RATIO:
        return [("", words)]

    top = min(w["top"] for w in words)
    bot = max(w["bottom"] for w in words)
    span = max(bot - top, 1.0)

    lo, hi = SPREAD_CENTRE[0] * width, SPREAD_CENTRE[1] * width
    # Consider only words that overlap the candidate spine band; the gutter must
    # be empty over most of the page height, so sample in horizontal slices.
    n_slices = 40
    slice_h = span / n_slices
    best: tuple[float, float, int] | None = None

    # candidate gutters from the words that intrude into the centre band
    centre_words = [w for w in words if w["x1"] > lo and w["x0"] < hi]
    intervals = [(w["x0"], w["x1"]) for w in centre_words]
    for a, b in _gaps(intervals, lo, hi, SPREAD_MIN_GUTTER * width):
        mid = 0.5 * (a + b)
        # how many horizontal slices are clear at this x?
        clear = 0
        for s in range(n_slices):
            y0 = top + s * slice_h
            y1 = y0 + slice_h
            occupied = any(w["x0"] < b and w["x1"] > a and
                           w["top"] < y1 and w["bottom"] > y0 for w in words)
            if not occupied:
                clear += 1
        if clear / n_slices >= SPREAD_MIN_SPAN:
            score = (b - a) * clear
            if best is None or score > best[2]:
                best = (mid, b - a, score)

    if best is None:
        return [("", words)]

    cut = best[0]
    left = [w for w in words if 0.5 * (w["x0"] + w["x1"]) < cut]
    right = [w for w in words if 0.5 * (w["x0"] + w["x1"]) >= cut]
    if min(len(left), len(right)) < MIN_COL_WORDS:
        return [("", words)]
    return [("L", left), ("R", right)]


# --------------------------------------------------------------------------- #
# 2. recursive XY-cut
# --------------------------------------------------------------------------- #

def _bands(words: list[dict], min_gap: float) -> list[list[dict]]:
    if not words:
        return []
    top = min(w["top"] for w in words)
    bot = max(w["bottom"] for w in words)
    intervals = [(w["top"], w["bottom"]) for w in words]
    cuts = _gaps(intervals, top, bot, min_gap)
    if not cuts:
        return [words]
    edges = [top] + [0.5 * (a + b) for a, b in cuts] + [bot]
    out = []
    for i in range(len(edges) - 1):
        y0, y1 = edges[i], edges[i + 1]
        grp = [w for w in words if y0 <= 0.5 * (w["top"] + w["bottom"]) < y1]
        if grp:
            out.append(grp)
    return out or [words]


SPAN_TOLERANCE = 0.10      # share of lines allowed to bridge a column gutter


def _column_edges(lines: list[list[dict]], min_gap: float
                  ) -> list[tuple[float, float]]:
    """Column gutters, allowing a few lines to bridge them.

    A strict "no ink anywhere in this vertical strip" test finds nothing on a
    real magazine page, because one full-width heading or one rule line crosses
    every gutter and erases the evidence for all ninety lines beneath it. That
    single heading is why an entire three-column MD&A page was being read
    straight across. Counting *how many lines* cross a strip, and allowing a
    small share to, recovers the gutters the eye obviously sees.
    """
    if not lines:
        return []
    x0 = min(w["x0"] for ln in lines for w in ln)
    x1 = max(w["x1"] for ln in lines for w in ln)
    width = x1 - x0
    if width <= 0:
        return []
    nbins = 500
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

    allow = int(SPAN_TOLERANCE * len(lines))
    min_bins = max(1, int(min_gap / step))
    seps, run = [], None
    for k in range(nbins):
        if cover[k] <= allow:
            run = k if run is None else run
        else:
            if run is not None and k - run >= min_bins:
                seps.append((run, k - 1))
            run = None
    if run is not None and nbins - run >= min_bins:
        seps.append((run, nbins - 1))
    # Drop leading/trailing separators: those are margins, not gutters.
    seps = [s for s in seps if s[0] > 0 and s[1] < nbins - 1]
    if not seps:
        return []

    edges = [x0] + [x0 + 0.5 * (a + b + 1) * step for a, b in seps] + [x1]
    return [(edges[i], edges[i + 1]) for i in range(len(edges) - 1)]


def _crosses(line: list[dict], cuts: list[float]) -> bool:
    return any(w["x0"] < c < w["x1"] for w in line for c in cuts)


def split_band(words: list[dict], min_gap: float) -> list[list[list[dict]]]:
    """Split one horizontal band into reading-order segments.

    Returns a list of segments; each segment is a list of columns. A single-flow
    segment is `[[words]]`. Lines that bridge a gutter — headings, rules, tables
    laid across the measure — become their own single-flow segment in place, so
    they are never torn apart and never destroy the gutters for the lines around
    them.
    """
    if len(words) < 2 * MIN_COL_WORDS:
        return [[words]]
    lines = group_lines(words)
    spans = _column_edges(lines, min_gap)
    if len(spans) < 2:
        return [[words]]

    cuts = [spans[i][1] for i in range(len(spans) - 1)]

    segments: list[list[list[dict]]] = []
    buf: list[list[dict]] = []

    def flush():
        if not buf:
            return
        flat = [w for ln in buf for w in ln]
        cols = []
        for a, b in spans:
            grp = [w for w in flat if a <= 0.5 * (w["x0"] + w["x1"]) < b]
            if grp:
                cols.append(grp)
        # Do-no-harm guard. A narrow, sparse column beside a dense one is a
        # margin label (transcript speaker names), not a text column. Splitting
        # there would orphan every speaker name from the words they said.
        n = len(flat)
        if len(cols) < 2 or any(len(c) < max(MIN_COL_WORDS, MIN_COL_SHARE * n)
                                for c in cols):
            segments.append([flat])
        else:
            segments.append(cols)
        buf.clear()

    for ln in lines:
        if _crosses(ln, cuts):
            flush()
            segments.append([ln])
        else:
            buf.append(ln)
    flush()
    return segments


def xy_cut(words: list[dict], width: float, depth: int = 0,
           path: tuple[int, ...] = (), table_probe=None) -> list[Region]:
    """Recursively cut a word set into reading-order regions.

    `table_probe(region) -> bool` is injected by the caller (it is the grid
    builder in `tables.py`; importing it here would be circular). It answers the
    one question the geometry cannot: is this band a table?

    That question has to be asked *before* the vertical cut, because a table and
    a multi-column page look identical to a whitespace projection — both are
    text separated by clean vertical gutters. Cutting a four-column financial
    table into four column-regions reads it downwards, so the emitted line is
    `FY 2025-26 1,76,164 1,49,965 76,560 51.1%`: one column's worth of values
    with every row label stripped off. Letting the grid builder claim the band
    first is what prevents that, and it is a safe arbiter because it demands
    real column separators and mostly-numeric cells before it will accept.
    """
    if not words:
        return []
    if depth >= MAX_DEPTH:
        return [_leaf(words, path)]

    lh = line_height(words)
    bands = _bands(words, BAND_MIN_GAP * lh)

    out: list[Region] = []
    for bi, band in enumerate(bands):
        if table_probe is not None and len(band) >= MIN_COL_WORDS:
            cand = _leaf(band, path + (bi, 0))
            if table_probe(cand):
                cand.kind = "table"
                out.append(cand)
                continue
        segments = split_band(band, COL_MIN_GUTTER * width)
        single = len(segments) == 1 and len(segments[0]) == 1
        if single:
            if len(bands) == 1:
                # no progress on either axis — this is a leaf
                out.append(_leaf(band, path))
            else:
                out.extend(xy_cut(band, width, depth + 1, path + (bi, 0),
                                  table_probe))
            continue
        for si, cols in enumerate(segments):
            for ci, col in enumerate(cols):
                out.extend(xy_cut(col, width, depth + 1,
                                  path + (bi, si * 100 + ci), table_probe))
    return out


def _leaf(words: list[dict], path: tuple[int, ...]) -> Region:
    return Region(
        x0=min(w["x0"] for w in words),
        top=min(w["top"] for w in words),
        x1=max(w["x1"] for w in words),
        bottom=max(w["bottom"] for w in words),
        words=words,
        path=path,
    )


# --------------------------------------------------------------------------- #
# 3. public entry point
# --------------------------------------------------------------------------- #

def page_regions(page, table_probe=None) -> list[Region]:
    """Full geometry pass over one pdfplumber page, in reading order."""
    try:
        words = page.extract_words(use_text_flow=False, keep_blank_chars=False,
                                   extra_attrs=["size"])
    except Exception:
        words = page.extract_words()
    if not words:
        return []

    width, height = float(page.width), float(page.height)
    out: list[Region] = []
    for half, half_words in split_spread(words, width, height):
        # Cut inside the half only: its own width drives the gutter threshold,
        # otherwise a spread's absolute gutter is twice what a column needs.
        hw = (max(w["x1"] for w in half_words) -
              min(w["x0"] for w in half_words)) if half_words else width
        regions = xy_cut(half_words, hw if half else width,
                         table_probe=table_probe)
        for r in regions:
            r.half = half
        out.extend(regions)
    return out


def region_text(region: Region) -> str:
    """Plain text of a region, one visual line per output line."""
    return "\n".join(
        " ".join(w["text"] for w in ln) for ln in group_lines(region.words)
    )
