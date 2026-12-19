# TICKER — Cross-Vendor LLM Judge Calibration Report

_Generator: `openai:gpt-5.6-terra` · Cross-Vendor Judge: `gemini:gemini-3.6-flash` · Graded: 18/18 core questions._

> Purpose: eliminate same-vendor self-preference bias by grading OpenAI generator outputs with an independent vendor model against the same blind human labels (`evalset/human_grades.yaml`).

## 1. Cross-Vendor Calibration Against Blind Human Grades

**all** (n=18) — raw agreement 94.4% [83.3%, 100.0%], Cohen's κ 0.810 [0.471, 1.000] → _almost perfect_

| human \ judge | CORRECT | INCORRECT | PARTIAL | REFUSED |
| :--- | ---: | ---: | ---: | ---: |
| CORRECT | 15 | 0 | 0 | 0 |
| INCORRECT | 0 | 0 | 1 | 0 |
| PARTIAL | 0 | 0 | 0 | 0 |
| REFUSED | 0 | 0 | 0 | 2 |

**dev** (n=9) — raw agreement 88.9% [66.7%, 100.0%], Cohen's κ 0.710 [0.438, 1.000] → _substantial_

| human \ judge | CORRECT | INCORRECT | PARTIAL | REFUSED |
| :--- | ---: | ---: | ---: | ---: |
| CORRECT | 7 | 0 | 0 | 0 |
| INCORRECT | 0 | 0 | 1 | 0 |
| PARTIAL | 0 | 0 | 0 | 0 |
| REFUSED | 0 | 0 | 0 | 1 |

**holdout** (n=9) — raw agreement 100.0% [100.0%, 100.0%], Cohen's κ 1.000 [1.000, 1.000] → _almost perfect_

| human \ judge | CORRECT | REFUSED |
| :--- | ---: | ---: |
| CORRECT | 8 | 0 |
| REFUSED | 0 | 1 |


## 2. Inter-Judge Agreement (OpenAI Baseline Judge vs. Cross-Vendor Judge)

Raw agreement: **94.4%**, Cohen's κ: **0.835** (almost perfect).

| human \ judge | CORRECT | INCORRECT | PARTIAL | REFUSED |
| :--- | ---: | ---: | ---: | ---: |
| CORRECT | 14 | 0 | 0 | 0 |
| INCORRECT | 1 | 0 | 0 | 0 |
| PARTIAL | 0 | 0 | 1 | 0 |
| REFUSED | 0 | 0 | 0 | 2 |


## 3. Disagreement Audit (Human vs. Cross-Vendor Judge)

| item | human | cross-vendor | openai judge | judge reason |
| :--- | :--- | :--- | :--- | --- |
| core-17 | INCORRECT | PARTIAL | PARTIAL | The system correctly captures the Q3 FY26 margin outlook but misses the key Q4 FY26 detail regarding the analyst's impli |


## 4. Judge Cost & Latency

| calls | in_tokens | out_tokens | USD list | p50 ms | p95 ms | cache_hit |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| 18 | 18446 | 934 | 0.003 | 3,989.0 | 3,989.0 | 0.944 |

