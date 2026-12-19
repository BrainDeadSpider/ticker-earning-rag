"""evalkit — a small, domain-agnostic evaluation harness.

This package knows nothing about finance, retrieval-augmented generation, or
music. It knows about *items*, *systems*, *graders* and *agreement*. TICKER
supplies a finance rubric and a RAG system; AUX supplies a relevance rubric and
a recommender. Both get the same runner, the same calibration statistics and the
same report renderer, which is the only way two projects' numbers are actually
comparable rather than merely adjacent.

The contract is deliberately tiny:

    system:  (EvalItem) -> SystemOutput
    grader:  (EvalItem, SystemOutput) -> Grade

Everything else — caching, timing, bootstrap intervals, held-out calibration —
is the harness's job, and doing it once is why it is a package rather than a
notebook cell copied twice.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable, Protocol


@dataclass
class EvalItem:
    id: str
    query: str
    reference: str = ""                     # human-written gold answer, if any
    labels: dict[str, Any] = field(default_factory=dict)
    relevant: set[str] = field(default_factory=set)   # gold retrieval targets
    suite: str = "core"                     # core | refusal | adversarial | injection
    answerable: bool = True
    tags: list[str] = field(default_factory=list)


@dataclass
class SystemOutput:
    item_id: str
    text: str                               # what a human would read
    retrieved: list[str] = field(default_factory=list)   # ranked ids
    refused: bool = False
    evidence: list[str] = field(default_factory=list)    # excerpts shown to a grader
    meta: dict = field(default_factory=dict)
    error: str = ""


@dataclass
class Grade:
    item_id: str
    label: str
    reason: str = ""
    grader: str = ""                        # "human" | "judge:<model>"


class System(Protocol):
    def __call__(self, item: EvalItem) -> SystemOutput: ...


class Grader(Protocol):
    def __call__(self, item: EvalItem, out: SystemOutput) -> Grade: ...


@dataclass
class Record:
    item: EvalItem
    output: SystemOutput
    grades: dict[str, Grade] = field(default_factory=dict)
    metrics: dict[str, float] = field(default_factory=dict)


GraderFn = Callable[[EvalItem, SystemOutput], Grade]
