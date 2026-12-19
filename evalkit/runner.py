"""Running a system over a suite, and grading the results.

Sequential on purpose. Concurrency here would buy a couple of minutes on a
25-item suite and cost reproducible ordering in the cache and the logs; the
bottleneck in this project has never been wall-clock evaluation time.
"""

from __future__ import annotations

import json
import time
from dataclasses import asdict
from typing import Callable, Iterable

from .types import EvalItem, Grade, Record, SystemOutput


def run_suite(items: Iterable[EvalItem], system: Callable[[EvalItem], SystemOutput],
              on_item: Callable[[Record], None] | None = None) -> list[Record]:
    records: list[Record] = []
    for item in items:
        t0 = time.perf_counter()
        try:
            out = system(item)
        except Exception as e:                                   # noqa: BLE001
            out = SystemOutput(item_id=item.id, text="", refused=True, error=str(e))
        rec = Record(item=item, output=out)
        rec.metrics["latency_ms"] = round((time.perf_counter() - t0) * 1000, 1)
        records.append(rec)
        if on_item:
            on_item(rec)
    return records


def grade_records(records: list[Record],
                  grader: Callable[[EvalItem, SystemOutput], Grade],
                  name: str) -> list[Record]:
    for rec in records:
        rec.grades[name] = grader(rec.item, rec.output)
    return records


class LLMJudge:
    """Wraps any JSON-returning client into a Grader.

    The judge model must not be the generator model. Asking a model to grade its
    own output introduces self-preference bias that a calibration number will
    partly hide — the judge and the generator share the same blind spots, so they
    agree on the same mistakes. Different model, then calibrated against humans
    anyway, then reported on a held-out split.
    """

    def __init__(self, client, model: str, system_prompt: str, schema: dict,
                 build_user: Callable[..., str], stage: str = "judge",
                 max_tokens: int = 400):
        self.client = client
        self.model = model
        self.system_prompt = system_prompt
        self.schema = schema
        self.build_user = build_user
        self.stage = stage
        self.max_tokens = max_tokens

    @property
    def name(self) -> str:
        return f"judge:{self.model}"

    def __call__(self, item: EvalItem, out: SystemOutput) -> Grade:
        user = self.build_user(item.query, item.reference, out.text, out.evidence)
        try:
            data = self.client.complete_json(
                self.system_prompt, user, self.schema, model=self.model,
                stage=self.stage, max_tokens=self.max_tokens, temperature=0.0)
        except Exception as e:                                   # noqa: BLE001
            return Grade(item.id, "ERROR", str(e), self.name)
        return Grade(item.id, str(data.get("label", "ERROR")).upper(),
                     str(data.get("reason", "")), self.name)


def records_to_jsonl(records: list[Record], path: str) -> None:
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            item = asdict(r.item)
            item["relevant"] = sorted(item["relevant"])
            fh.write(json.dumps({
                "item": item,
                "output": asdict(r.output),
                "grades": {k: asdict(v) for k, v in r.grades.items()},
                "metrics": r.metrics,
            }, ensure_ascii=False) + "\n")
