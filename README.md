# TICKER — an earnings-call RAG analyst that refuses to make up numbers

Retrieval-augmented question answering over Indian earnings-call transcripts and
annual-report MD&A sections, built around one idea: **in financial documents,
citations are not enough.**

A citation proves a passage exists. It does not prove the sentence in front of it
is true. The characteristic failure of RAG on financial text is a fluent,
well-cited answer containing a figure that appears nowhere in the source — and
that answer is more dangerous than a refusal, because the citation makes it look
checked.

So every figure this system emits is verified against the excerpt it cites,
**before the answer is returned**, and a claim that fails verification does not
reach the user.

```
question ─→ hybrid retrieval ─→ generate ─→ VERIFY ─→ gate ─→ answer
             BM25 + dense          claims     quotes    drop     with
              via RRF              + quotes   numbers   failing  citations
                                              scale     claims
```

---

## What it does, concretely

```console
$ ticker ask "What was consolidated revenue this quarter, and how did margins move?"

✓ Consolidated revenue for the quarter stood at Rs. 1,23,456 crore, compared with
  Rs. 1,09,837 crore in the corresponding quarter of the previous year.
    └─ Acme Chemicals Q2 FY25 earnings call (p.1, Rohan Malhotra)  [acme_q2fy25_call#c0002]
       "Consolidated revenue for the quarter stood at Rs. 1,23,456 crore, compared
        with Rs. 1,09,837 crore in the corresponding quarter"

≈ That represents growth of 12.4% year on year.
    └─ Acme Chemicals Q2 FY25 earnings call (p.1, Rohan Malhotra)  [acme_q2fy25_call#c0002]
       computed: growth_pct of Rs. 1,23,456 crore, Rs. 1,09,837 crore

[1 claim redacted — failed source verification]
    ✗ Management guided to a 25% margin for the full year…  (25%)

answered · retriever=hybrid · gate=redact · retrieve 41ms · generate 1,832ms · verify 3ms
```

`✓` grounded — every figure is in the cited excerpt.
`≈` derived — computed in one step from figures that are.
`✗` redacted — the system drafted it and then refused to show it.

---

## The problem, stated precisely

Ask a RAG system "what was operating margin?" and it retrieves the right page and
writes "operating margin was 23.9%" when the page says 23.6%. Everything about
that output is correct except the number, which is the only part anyone wanted.

Three things make this hard enough to be worth building for:

**1. Indian financial notation is not one notation.** The same quantity is
written `₹1,23,456 crore`, `Rs. 1.23 lakh crore`, `INR 1,234.56 bn`. Substring
matching flags all of these as hallucinations. Every numeral has to be parsed to
a canonical value before anything can be compared.

**2. Correct answers contain numbers that are not in the source.** A YoY growth
rate, a margin, a segment delta — these are *computed* from quoted figures, not
quoted. The first version of this verifier flagged every one of them as a
hallucination, which produced a metric so pessimistic it was useless.

**3. Tables carry their unit in the header.** A cell reading `68,120` under a
column headed `(Rs. crore)` means ₹68,120 crore. A verifier that does not know
the document's reporting scale marks every table-derived figure as fabricated.

---

## How verification works

For each numeral in each claim, in order:

| check | outcome | example |
|:---|:---|:---|
| present in the cited excerpt | **quoted** | `₹1,23,456 crore` ← written in the source |
| present at the excerpt's reporting scale | **quoted** *(implied scale)* | `₹68,120 crore` ← cell `68,120` under `(Rs. crore)` |
| one arithmetic step from figures that are | **derived** | `12.4%` ← growth from `1,23,456` and `1,09,837` |
| present in another excerpt this answer cites | **quoted** *(cross)* | weaker evidence, reported separately |
| none of the above | **ungrounded** | the claim is redacted |

**Tolerance is precision-based, not relative.** This matters more than it sounds.
An earlier version used a 0.1% relative tolerance, and 0.1% of ₹1,23,456 crore is
₹123 crore of slack — so a fabricated `₹1,23,459 crore` passed as grounded. The
rule now is:

- **exact** — the two figures agree at the *finer* of the two written precisions
- **rounding** — they agree at the *coarser* precision, so `about ₹1.2 lakh crore`
  grounds `₹1,23,456 crore` but `₹1,23,459 crore` does not

Both buckets are reported separately, so you can see how much of the grounding
rate depends on the looser rule. ([`src/ticker/numerics.py`](src/ticker/numerics.py),
tested in [`tests/test_numerics.py`](tests/test_numerics.py).)

**Quotes are checked too.** The cheapest way to fake a citation is to cite a real
excerpt and paraphrase inside the quotation marks. The quote is matched
character-by-character against the chunk after normalisation; `absent` fails the
citation, and a claim with a failed citation is dropped *even if its numbers check
out*. A broken evidence chain is the thing that failed.

### The gate is in the serving path

Most RAG projects measure hallucination offline and ship the raw output anyway —
the eval is a report card and the user still gets the wrong number. Here the
verifier runs on every answer, under one of three policies:

- `strict` — any failing claim voids the answer
- `redact` — failing claims are removed, the rest is returned and marked *(default)*
- `annotate` — nothing removed, failures flagged *(the ungated baseline)*

**This is a trade-off, not a free win.** Redaction lowers the ungrounded rate
*and* lowers coverage — sometimes the model was right and the verifier could not
confirm it. `reports/REPORT.md` prints both columns side by side, because the
grounding number alone is meaningless: a gate that drops everything reports a
perfect score.

---

## Retrieval

Three interchangeable retrievers; the report is an ablation, not an assertion.

- **BM25**, implemented directly rather than imported ([`retrieve/bm25.py`](src/ticker/retrieve/bm25.py)).
  It is the baseline everything else is measured against, and quoting a lift over
  a baseline whose parameters you cannot explain is the failure mode this whole
  project exists to avoid. The tokenizer is the part that matters: `1,23,456` and
  `123456` must collide, `23.6%` must yield `23.6`, tickers and fiscal periods
  must survive. Exact figures and finance jargon are where lexical retrieval
  genuinely beats embeddings.
- **Dense** — `bge-small-en-v1.5` with its asymmetric query prefix. Falls back to
  a TF-IDF + truncated-SVD encoder so the entire test suite and evaluation
  pipeline run with no torch install. Every run records which encoder produced it.
- **Hybrid** — Reciprocal Rank Fusion, `1/(k + rank)` summed across retrievers.
  RRF rather than a weighted score sum because BM25 scores and cosine
  similarities live on incomparable scales; normalising and tuning a weight works
  until the query mix changes, and it can be overfitted to a 28-question eval set.
  RRF reads only ranks and has one parameter that barely matters.

### Chunking is structure-aware, and each rule fixed something

1. **Tables are never split and never merged with prose.** Half a table is a grid
   of numbers with no header row.
2. **Chunks never cross a section boundary.** Prepared remarks and Q&A are not
   stapled together.
3. **A question is packed with the answer that follows it.** Retrieval on "why did
   margins fall?" surfaces the *analyst's question*; the answer is in the next
   speaker turn. This change moved Recall@5 more than switching retrievers did.
4. **Oversized turns split with overlap, and the speaker header repeats**, so
   attribution survives the split.

Attribution is resolved at ingest and printed in the answer. "Margins will recover
next quarter" is guidance if a CFO said it and a *question* if an analyst asked
it, and a citation that cannot tell you which is worse than no citation.

---

## Evaluation

28 hand-written questions in three suites, chosen so no single metric can be
gamed without visibly wrecking another.

| suite | n | measures | the failure it catches |
|:---|---:|:---|:---|
| **core** | 18 | retrieval, correctness, grounding | wrong figures in fluent answers |
| **refusal** | 6 | abstention on out-of-corpus questions | inventing an answer rather than saying no |
| **adversarial** | 4 | false premises stated as fact | agreeing with the premise and retrieving "support" |

Abstention is reported **two-sided**: correct-refusal rate on unanswerable
questions *and* false-refusal rate on answerable ones. Either alone is trivially
gamed — refuse everything and hallucination goes to zero.

### The judge is calibrated, on a held-out split

An LLM-as-judge score is not a measurement until you know how often the judge
agrees with a human.

- The judge is **not** the generator, and may not even be the same vendor —
  `generation.provider` and `judge.provider` are configured separately, so an
  OpenAI generator can be graded by an Anthropic judge. A model grading its own
  output shares its own blind spots and agrees with its own mistakes.
- Agreement is reported as **Cohen's κ**, not raw agreement. With four skewed
  labels a judge that answers CORRECT every time scores ~70% raw; κ removes that
  floor.
- The rubric is iterated against a **dev** split. The number reported is measured
  on the **holdout** split the rubric never saw. Reporting the tuned-on number is
  the same error as quoting in-sample R².
- Every headline metric carries a 2,000-sample bootstrap interval, and comparisons
  between retrievers are **paired**. On 18 core items the intervals are wide. That is
  the intended effect.

---

## Results

All figures below are auto-generated directly by `ticker report` and `tools/run_cross_vendor_judge.py` into [`reports/REPORT.md`](reports/REPORT.md) and [`reports/CROSS_VENDOR_JUDGE.md`](reports/CROSS_VENDOR_JUDGE.md).

| Metric | Measured result |
|:---|:---|
| **Corpus** | 12 filings, 852 table- and speaker-aware chunks · 6 NSE companies (Asian Paints, Eternal, Infosys, Kotak Mahindra Bank, Reliance Industries, TCS · Q3/Q4 FY26 calls & FY26 MD&As) |
| **Retrieval (Recall@5)** | BM25 `0.722` [0.528, 0.917] · Dense (`bge-small-en-v1.5`) `0.722` [0.528, 0.889] · **Hybrid (RRF) `0.833`** [0.667, 0.972] (+11.1 pp vs both; paired P(hybrid > BM25) = `0.961`) |
| **Answer quality (core, n=18)** | Ungated (`annotate`): 14 CORRECT / 1 PARTIAL / 1 INCORRECT / 2 REFUSED (`77.8%` correct) · Gated (`redact`): 13 / 1 / 1 / 3 (`72.2%` correct) |
| **Numeral grounding gate** | Ungrounded numerals **`5.1%` pre-gate → `0.0%` post-gate** at **`94.6%` claim retention** (35/37 claims returned; 39 numerals audited, 2 derived, 0 uncited) |
| **Abstention (18 ans / 10 unans)** | **`90.0%` correct refusal** · `11.1%` false refusal · **`0.857` F1** (`0.818` precision, `0.900` recall) |
| **Cross-vendor judge calibration** | Gemini judge grading OpenAI generator vs blind human labels: **`94.4%` agreement, Cohen's κ = `0.810`** [0.471, 1.000] overall (n=18); `100%` (9/9) on holdout; inter-judge κ = `0.835` |
| **Cost / latency (list price)** | `$0.009`/query generate (`p50 = 2,364 ms`, `p95 = 3,371 ms`) · `$0.007`/call baseline judge · `$0.003` total across 18 cross-vendor judge calls |

The failure log in §7 of [`reports/REPORT.md`](reports/REPORT.md) is kept deliberately — including both claims redacted by the gate (`core-15`, `core-16`) and the judge disagreement audit (`core-17`). During model sweeps we also caught generator reward-hacking via verbatim passage copying and added copy-detection and fiscal-period scope checks.

---

## Running it

```bash
pip install -e ".[llm,dense,dev]"
python scripts/check_setup.py   # diagnoses common install issues

cp data/manifest.example.yaml data/manifest.yaml
# drop 10-15 public earnings-call / MD&A PDFs into data/raw/ and list them in data/manifest.yaml

make ingest      # PDFs -> layout/table/speaker blocks -> chunks
make index       # builds data/index/ (BM25 + dense encoder; gitignored due to ~128 MB size)
make eval        # all suites, both gate policies (annotate vs redact)
make calibrate   # judge vs human grades
make report      # -> reports/REPORT.md

ticker ask "How did management explain the margin decline?"
```

On Windows without GNU `make`, use `.\make.bat <target>` (e.g. `.\make.bat index`, `.\make.bat test`).

Works with **OpenAI, Anthropic, or Gemini** (via `OPENAI_API_KEY`, `ANTHROPIC_API_KEY`, or `GEMINI_API_KEY` in `.env` or your environment; run `ticker models` for model IDs).

**No API key?** Everything except live generation runs offline:

```bash
pytest                                  # 63 tests, no key, no network
ticker ask "..." --provider mock        # deterministic extractive stand-in
ticker ask "..." --provider mock --mock-mode hallucinating   # watch the gate fire
```

The `hallucinating` mock cites a genuine excerpt and perturbs one digit — a
confident, well-cited, wrong number. It is how the verifier's own tests prove the
verifier works rather than asserting that it would.

---

## Scope, stated up front

**10–15 documents, not 500.** Depth over breadth is a deliberate choice, not a
limitation I am hiding. Every evaluation question is hand-graded against documents
I have read, which is what makes retrieval quality measurable at all. At 500
documents the eval set would have to be synthetic, and a synthetic eval set
measures a model's agreement with a model.

**No fine-tuning.** RAG is the correct architecture here: a new quarter means new
documents (freshness), citations are mandatory, and the corpus is tiny. Fine-tuning
wins on style, latency and narrow closed domains — this is none of those.

**Not financial advice.** This is a research assistant that answers questions about
documents with citations. It does not value securities, recommend positions, or
forecast. The prompt forbids it and nothing in the corpus supports it.

---

## Layout

```
src/ticker/
  numerics.py          numeral parsing, canonicalisation, matching, derivations
  ingest/              pdf_parse · layout · tables · segment (speakers, sections) · chunk
  retrieve/            bm25 (from scratch) · dense (pluggable) · multiquery · index (RRF)
  llm/                 client (cache, cost ledger, mock) · prompts
  verify/              quotes · numbers · gate
  agent/               deterministic NetworkX+SQLite fact KG · LangGraph verification-retry loop
  answer.py            retrieve -> generate -> verify -> gate
  evaluate.py          suites, ablations, report assembly
evalkit/               domain-agnostic harness, shared with AUX
  types · runner · judge · calibration (κ, bootstrap, splits) · metrics · report
evalset/               28 hand-written questions + blind human grades
reports/               auto-generated REPORT.md & CROSS_VENDOR_JUDGE.md
tests/                 63 tests, including end-to-end verification and agent/KG checks
```

See [`docs/DESIGN.md`](docs/DESIGN.md) for architecture decisions and tradeoffs.

`evalkit/` knows nothing about finance. It knows about items, systems, graders and
agreement. TICKER supplies a finance rubric and a RAG system; AUX supplies a
relevance rubric and a recommender. Both get the same runner, the same calibration
statistics and the same report renderer — which is the only reason the two
projects' numbers are comparable rather than merely adjacent.
