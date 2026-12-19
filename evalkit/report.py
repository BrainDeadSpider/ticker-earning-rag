"""Markdown rendering.

The report is generated, never hand-written. A hand-maintained results table in
a README drifts from the code within about two commits, and the drifted version
is the one that ends up on a CV.
"""

from __future__ import annotations

from typing import Any, Sequence


def table(headers: Sequence[str], rows: Sequence[Sequence[Any]],
          align: str | None = None) -> str:
    def cell(x: Any) -> str:
        if isinstance(x, float):
            return f"{x:.3f}" if abs(x) < 1000 else f"{x:,.1f}"
        return "" if x is None else str(x)

    align = align or ("l" + "r" * (len(headers) - 1))
    sep = {"l": ":---", "r": "---:", "c": ":---:"}
    out = ["| " + " | ".join(str(h) for h in headers) + " |",
           "| " + " | ".join(sep.get(a, "---") for a in align[:len(headers)]) + " |"]
    for r in rows:
        out.append("| " + " | ".join(cell(c) for c in r) + " |")
    return "\n".join(out)


def ci(point: float, low: float, high: float, pct: bool = False) -> str:
    if point != point:
        return "n/a"
    f = (lambda v: f"{v * 100:.1f}%") if pct else (lambda v: f"{v:.3f}")
    return f"{f(point)} [{f(low)}, {f(high)}]"


def kv_block(d: dict, title: str = "") -> str:
    lines = [f"**{title}**", ""] if title else []
    lines.append(table(["metric", "value"], [[k, v] for k, v in d.items()]))
    return "\n".join(lines)


def section(title: str, body: str, level: int = 2) -> str:
    return f"\n{'#' * level} {title}\n\n{body}\n"


def confusion_table(matrix: dict[str, dict[str, int]], labels: list[str]) -> str:
    headers = ["human \\ judge"] + labels
    rows = [[h] + [matrix.get(h, {}).get(j, 0) for j in labels] for h in labels]
    return table(headers, rows)
