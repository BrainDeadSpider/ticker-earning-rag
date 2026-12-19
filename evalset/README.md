# The eval set is the project

Three flagship builds, and this is the one whose value is concentrated almost
entirely in a hand-made artifact: 25 questions, written by reading the documents,
with reference answers a human wrote and page-level gold labels a human assigned.

That is roughly four hours of unglamorous work, and it is what makes every number
in `reports/REPORT.md` mean something. A RAG system without a hand-graded eval set
is a demo. The eval set is the difference between "I built a RAG pipeline" — which
is a weekend and a tutorial — and "here is what it gets right, here is what it gets
wrong, and here is how I know."

## Files

| file | what it is | who writes it |
|:---|:---|:---|
| `questions.yaml` | 25 questions across 3 suites, with references and gold pages | you, from the PDFs |
| `human_grades.yaml` | your grade for each answered item | you, before seeing the judge's |

## The order matters

1. Build the corpus (`ticker ingest`).
2. Write `questions.yaml` **by reading the PDFs**, before running the system.
3. `ticker eval` — produces answers and judge grades.
4. Grade `human_grades.yaml` from the run artifacts, without looking at the judge's labels.
5. `ticker calibrate` — agreement on a held-out split.
6. `ticker report`.

Doing step 2 after step 3 produces questions the system happens to answer well,
and the eval set becomes a mirror. It is the single easiest way to accidentally
lie in a results table.
