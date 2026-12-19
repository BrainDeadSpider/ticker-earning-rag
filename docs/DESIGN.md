# TICKER — design note

One page on why the system is shaped this way. Written for someone who will ask
follow-up questions.

## The thesis

Retrieval-augmented generation over financial documents has one failure mode that
matters commercially: a fluent, correctly-cited answer containing a fabricated
figure. Citations do not prevent it — they disguise it, because a citation makes
an answer look checked.

The design consequence: **verification belongs in the serving path, not in the
evaluation report.** Everything else follows from that.

## Decisions

**The answer is a structured object, not a string.** The model emits claims, each
carrying exactly one citation and one verbatim quote. That is what makes claim-level
verification and claim-level redaction possible at all. A free-text answer can only
be accepted or rejected whole; a claim list degrades gracefully — the two verified
sentences are returned and the third is dropped.

**Every prompt instruction has an automated check behind it.** Instructions that
could not be checked were removed. An unenforceable rule in a prompt is a rule you
are trusting the model to follow, which is precisely the thing this project declines
to do.

| instruction | enforcement |
|:---|:---|
| quote verbatim | `verify/quotes.py` — normalised character match |
| one excerpt per claim | the JSON schema |
| operands must appear in the excerpts | `verify/numbers.py` — derivation pool |
| refuse when unsupported | the refusal suite |

**Tolerance is precision-based.** A relative tolerance is catastrophically loose at
scale — 0.1% of ₹1,23,456 crore is ₹123 crore, so a fabricated figure ₹100 crore
from the source scores as grounded. `exact` means agreement at the finer of the two
written precisions; `rounding` means agreement at the coarser. Both are reported.

**Derived figures are a first-class category.** Growth rates, margins and deltas are
computed from quoted numbers, not quoted. Treating them as hallucinations produces a
metric nobody acts on; folding them silently into "grounded" produces a metric that
means nothing. Three buckets, reported separately.

**BM25 is written out, not imported.** It is the baseline the dense retriever has to
beat, and it earns its place through the tokenizer — collapsing `1,23,456` to
`123456`, preserving `23.6%` and fiscal periods. Exact figures and rare jargon are
where lexical retrieval genuinely wins.

**RRF, not weighted score fusion.** BM25 scores and cosine similarities are on
incomparable scales. A tuned weight fits a query distribution, not a truth, and can
be overfitted to a 25-item eval set. RRF reads only ranks.

**The judge is a different, stronger model than the generator, and it is calibrated
on a held-out split.** Self-grading shares blind spots. Reporting agreement measured
on the items the rubric was tuned against is in-sample R² wearing a different hat.

## Rejected

| option | why not |
|:---|:---|
| 500-document corpus | the eval set would have to be synthetic, and a synthetic eval measures a model's agreement with a model |
| fine-tuning on transcripts | new quarter = new documents; citations are mandatory; corpus is tiny. RAG is correct here |
| a vector database | 852 chunks. numpy matmul is the right size; adding an external vector DB adds ops complexity for zero retrieval gain |
| Spark / Airflow | same reasoning, one project over |
| cross-encoder reranking | real gain, but it is the "what I would do next" answer and the pipeline should be defensible before it is deep |
| GPT-as-judge without calibration | an uncalibrated judge score is not a measurement |

## Known limitations

- **n=28 (18 core, 10 unanswerable).** Every interval is wide. Reported deliberately rather than hidden behind
  point estimates.
- **Scanned PDFs are refused, not OCR'd.** Ingest fails loudly and names the pages.
  A pipeline that silently returns nothing for a page produces a corpus you do not
  have and metrics measured on it.
- **Cross-excerpt grounding is weaker evidence** — the figure is somewhere in what
  the system read, but not where the system said it was. Counted separately.
- **The derivation search is one arithmetic step.** Two steps is the model's own
  reasoning, and there is no principled way to verify it against the source.
- **Implied-scale matching depends on a correct manifest.** If `reporting_scale` is
  wrong, table-derived figures ground against the wrong magnitude. Manifest errors
  are the most likely source of a silently wrong grounding rate.

## What I would build next

1. **Cross-encoder reranking** over the RRF pool — the largest expected retrieval
   gain per line of code.
2. **Numeric-aware retrieval** — index canonical numeral values, so "which quarter
   had revenue near ₹1.2 lakh crore" becomes a range query rather than a text match.
3. **Table-cell-level citation** — cite the row and column, not the page. The unit
   ambiguity that `reporting_scale` currently patches is really a citation-granularity
   problem.
