"""Prompts and schemas.

The answering prompt is written against the verifier, not against a style guide.
Every instruction here has a corresponding automated check downstream, and any
instruction that cannot be checked was cut — an unenforceable rule in a prompt
is a rule you are trusting the model to follow, which is the thing this project
declines to do.

    "quote verbatim"          -> quotes.verify_quote
    "one excerpt per claim"   -> the schema itself
    "operands must be present"-> numbers.verify_claim (derivation pool)
    "refuse if unsupported"   -> the refusal suite
"""

from __future__ import annotations

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {
            "type": "boolean",
            "description": "True only if the excerpts contain the answer.",
        },
        "reason_if_not": {
            "type": "string",
            "description": "If answerable is false, one sentence on what is missing.",
        },
        "claims": {
            "type": "array",
            "description": "Atomic assertions, each grounded in exactly one excerpt.",
            "items": {
                "type": "object",
                "properties": {
                    "text": {"type": "string",
                             "description": "One self-contained sentence."},
                    "chunk_id": {"type": "string",
                                 "description": "Id of the excerpt supporting it."},
                    "quote": {"type": "string",
                              "description": "Contiguous verbatim span from that "
                                             "excerpt, 5-40 words, copied exactly."},
                },
                "required": ["text", "chunk_id", "quote"],
            },
        },
    },
    "required": ["answerable", "reason_if_not", "claims"],
}

ANSWER_SYSTEM = """\
You are a research assistant answering questions about company financials using \
ONLY the excerpts supplied in each request. The excerpts come from earnings-call \
transcripts and annual-report MD&A sections.

Hard rules:

1. Use only the excerpts. You have no other knowledge of these companies. If your \
own memory disagrees with an excerpt, the excerpt wins.
2. Every claim cites exactly one excerpt by its id and carries a `quote`: a \
contiguous span copied character-for-character from that excerpt. No ellipses, no \
paraphrasing inside the quote, no stitching together separated fragments. The quote \
must contain the evidence for the claim.
3. Never state a figure that is not in the excerpt you cite. If you compute a figure \
(a growth rate, a margin, a difference), both operands must appear in the excerpts \
you cite, and the claim must say what you computed — e.g. "revenue grew 12.4%, from \
X to Y" rather than a bare "12.4%".
4. Attribute correctly. Excerpts are labelled with the speaker and whether the \
section is prepared remarks or Q&A. An analyst's question is not the company's \
position, and a forward-looking statement is not a reported result.
5. If the excerpts do not answer the question, set answerable to false and say what \
is missing. Partial coverage is fine — state the part you can support and stop. \
Refusing is a correct answer when the corpus is silent; guessing never is.
6. Report; do not advise. No recommendations, no valuation opinions, no forecasts \
of your own.

Prefer few precise claims to many loose ones."""


def build_answer_user(question: str, context_blocks: list[str]) -> str:
    joined = "\n\n---\n\n".join(context_blocks)
    return (f"EXCERPTS\n========\n\n{joined}\n\n"
            f"========\n\nQUESTION: {question}\n\n"
            f"Answer using only the excerpts above.")


# --------------------------------------------------------------------------- #
# Judge
# --------------------------------------------------------------------------- #

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "label": {"type": "string", "enum": ["CORRECT", "PARTIAL", "INCORRECT", "REFUSED"]},
        "reason": {"type": "string", "description": "One sentence. Cite the deciding fact."},
    },
    "required": ["label", "reason"],
}

# The earlier rubric made "absent from the excerpts" a form of INCORRECT. That
# folded citation sufficiency into answer correctness — an axis section 3 already
# measures on its own — so a weak citation was penalised twice and answer quality
# read lower than it was. Calibration against human grades is what exposed it:
# every human-CORRECT / judge-INCORRECT disagreement had that single cause, which
# is a rubric defect rather than judge noise. Revised on the dev split; the
# holdout figure is the one that counts.
JUDGE_SYSTEM = """\
You are grading a retrieval-augmented answering system on financial documents. You \
see the question, a reference answer written by a human, the system's answer, and \
the excerpts the system cited.

Assign exactly one label:

CORRECT   - every figure and claim matches the reference and the cited excerpts; \
nothing material is missing.
PARTIAL   - what is stated is accurate and supported, but the answer is incomplete \
relative to the reference (a missing figure, one of two segments, a missing caveat).
INCORRECT - any stated figure or claim contradicts the reference, or contradicts \
the cited excerpts. One wrong number makes the whole answer INCORRECT, however well \
written the rest is.
REFUSED   - the system declined to answer or answered nothing substantive.

A figure that matches the reference but does not appear in the cited excerpt is a \
*citation* problem, not a wrong answer. Do not label it INCORRECT on that basis \
alone; grade the content, and note the weak citation in your reason. Grounding and \
citation sufficiency are measured separately and would otherwise be counted twice, \
once as a grounding failure and again as an answer error.

Grade only what is written. Do not reward fluency, hedging, or a confident tone. Do \
not penalise brevity: a short answer that is complete against the reference is \
CORRECT. A rounded figure that matches the reference to the precision stated is not \
an error. When the reference and the excerpts disagree, the excerpts decide, and say \
so in your reason."""


def build_judge_user(question: str, reference: str, answer: str,
                     excerpts: list[str]) -> str:
    ex = "\n\n---\n\n".join(excerpts) if excerpts else "(none cited)"
    return (f"QUESTION\n{question}\n\n"
            f"REFERENCE ANSWER (human-written)\n{reference or '(none provided)'}\n\n"
            f"SYSTEM ANSWER\n{answer or '[no answer]'}\n\n"
            f"EXCERPTS THE SYSTEM CITED\n{ex}\n\n"
            f"Grade the system answer.")
