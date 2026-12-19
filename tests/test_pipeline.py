"""Chunking, quote verification, the gate, and the metrics."""

import pytest

from evalkit.calibration import agreement, cohens_kappa, split_items
from evalkit.metrics import bootstrap_ci, mrr, ndcg_at_k, prf, recall_at_k
from ticker.ingest.chunk import chunk_document, context_block, search_text
from ticker.ingest.segment import segment
from ticker.models import Answer, Block, Citation, Claim, DocMeta
from ticker.verify.gate import apply_gate, verification_stats
from ticker.verify.numbers import apply_to_claim, verify_numbers
from ticker.verify.quotes import verify_quote


META = DocMeta(doc_id="d1", company="Acme", ticker="ACME", doc_type="earnings_call",
               fiscal_period="Q2 FY25", period_end="2024-09-30", source_url="x",
               path="x.pdf")


def blocks(*specs):
    return [Block("d1", p, i, kind, text) for i, (p, kind, text) in enumerate(specs)]


# --------------------------------------------------------------------------- #
# Segmentation
# --------------------------------------------------------------------------- #

def test_speaker_and_role_resolution():
    bs = blocks(
        (1, "paragraph", "Moderator: Welcome to the call."),
        (1, "paragraph", "Rohan Malhotra: Revenue was Rs. 100 crore."),
        (2, "paragraph", "We will now begin the question-and-answer session."),
        (2, "paragraph", "Moderator: The next question is from the line of Priya Nair."),
        (2, "paragraph", "Priya Nair: What about margins?"),
    )
    out = segment(bs, "earnings_call", ["Rohan Malhotra"])
    assert out[0].role == "operator"
    assert out[1].role == "management"
    assert out[4].speaker == "Priya Nair" and out[4].role == "analyst"
    assert out[4].section == "Q&A"


def test_document_title_is_not_a_speaker():
    """'Earnings Conference Call - Q2 FY25' matched the speaker pattern when the
    em-dash was allowed as a name/utterance separator."""
    out = segment(blocks((1, "paragraph", "Earnings Conference Call \u2014 Q2 FY25")),
                  "earnings_call", [])
    assert out[0].speaker is None


# --------------------------------------------------------------------------- #
# Chunking
# --------------------------------------------------------------------------- #

def test_tables_are_atomic():
    table = "| Segment | Q2 |\n| --- | --- |\n| Specialty | 68,120 |"
    bs = segment(blocks((1, "paragraph", "Some prose. " * 20),
                        (1, "table", table),
                        (1, "paragraph", "More prose. " * 20)), "earnings_call", [])
    chunks = chunk_document(bs, META)
    tables = [c for c in chunks if c.kind == "table"]
    assert len(tables) == 1
    assert tables[0].text == table          # never split, never merged with prose


def test_question_is_packed_with_its_answer():
    """The single change that moved Recall@5 most: retrieval finds the question,
    so the answer has to be in the same chunk or the model has to invent it."""
    bs = segment(blocks(
        (2, "paragraph", "We will now begin the question-and-answer session."),
        (2, "paragraph", "Moderator: The next question is from the line of Priya Nair."),
        (2, "paragraph", "Priya Nair: How should we think about margin sustainability?"),
        (2, "paragraph", "Rohan Malhotra: A normalised range is closer to 22% to 23%."),
    ), "earnings_call", ["Rohan Malhotra"])
    chunks = chunk_document(bs, META, min_tokens=5)
    joined = [c for c in chunks if "margin sustainability" in c.text]
    assert joined and "22% to 23%" in joined[0].text


def test_chunks_do_not_cross_sections():
    bs = segment(blocks(
        (1, "paragraph", "Rohan Malhotra: " + "Prepared content. " * 12),
        (2, "paragraph", "We will now begin the question-and-answer session."),
        (2, "paragraph", "Priya Nair: " + "A question. " * 12),
    ), "earnings_call", ["Rohan Malhotra"])
    for c in chunk_document(bs, META, min_tokens=5):
        assert not ("Prepared content" in c.text and "A question" in c.text)


def test_fragments_are_merged_away():
    bs = segment(blocks((1, "paragraph", "Title"), (1, "paragraph", "Subtitle"),
                        (1, "paragraph", "Body text. " * 40)), "earnings_call", [])
    chunks = chunk_document(bs, META, min_tokens=30)
    assert all(c.n_tokens >= 20 or c is chunks[-1] for c in chunks)


def test_search_text_includes_metadata_but_chunk_text_does_not():
    """Quote verification runs against `text`, so a model can never 'quote' a
    header we generated and have it pass as source evidence."""
    bs = segment(blocks((1, "paragraph", "Revenue was Rs. 100 crore. " * 8)),
                 "earnings_call", [])
    c = chunk_document(bs, META)[0]
    assert "Acme" in search_text(c) and "Acme" not in c.text
    assert c.chunk_id in context_block(c)


# --------------------------------------------------------------------------- #
# Quote verification
# --------------------------------------------------------------------------- #

CHUNK = ("Consolidated revenue for the quarter stood at Rs. 1,23,456 crore, "
         "compared with Rs. 1,09,837 crore in the corresponding quarter.")


def test_exact_quote():
    assert verify_quote("revenue for the quarter stood at Rs. 1,23,456 crore", CHUNK)[0] == "exact"


def test_quote_tolerates_pdf_whitespace_noise():
    noisy = "revenue  for the\nquarter stood at Rs. 1,23,456 crore"
    assert verify_quote(noisy, CHUNK)[0] in ("exact", "near")


def test_paraphrase_inside_quote_marks_is_rejected():
    """The cheapest way to fake a citation: cite a real chunk, paraphrase inside
    the quotation marks. Reads as evidence, survives a skim, is false."""
    status, _ = verify_quote(
        "revenue for the period came in at about one lakh crore rupees", CHUNK)
    assert status == "absent"


def test_trivially_short_quote_is_rejected():
    assert verify_quote("revenue", CHUNK)[0] == "absent"


# --------------------------------------------------------------------------- #
# Gate
# --------------------------------------------------------------------------- #

def make_claim(text, quote, verdict):
    c = Claim(text=text, citation=Citation(chunk_id="d1#c0000", quote=quote))
    c.citation.quote_status = "exact"
    c.verdict = verdict
    return c


def test_redact_keeps_good_claims_and_drops_bad():
    a = Answer(question="q", status="answered", claims=[
        make_claim("Revenue was Rs. 1,23,456 crore.", "x", "grounded"),
        make_claim("Margin was 40%.", "x", "ungrounded")])
    apply_gate(a, "redact")
    assert a.status == "partial"
    assert len(a.claims) == 1 and len(a.dropped_claims) == 1


def test_strict_voids_the_whole_answer():
    a = Answer(question="q", status="answered", claims=[
        make_claim("Good.", "x", "grounded"), make_claim("Bad.", "x", "ungrounded")])
    apply_gate(a, "strict")
    assert a.status == "refused" and not a.claims


def test_annotate_changes_nothing_but_flags():
    a = Answer(question="q", status="answered",
               claims=[make_claim("Bad.", "x", "ungrounded")])
    apply_gate(a, "annotate")
    assert a.status == "answered" and len(a.claims) == 1 and a.notes


def test_uncited_claim_fails_even_with_valid_numbers():
    """Precedence: a broken evidence chain dominates. The numbers happening to be
    right does not repair a citation that does not exist."""
    c = Claim(text="Revenue was Rs. 1,23,456 crore.",
              citation=Citation(chunk_id="d1#c0000", quote="not in the source at all"))
    c.citation.quote_status = "absent"
    apply_to_claim(c, CHUNK)
    assert c.verdict == "uncited"
    a = Answer(question="q", status="answered", claims=[c])
    apply_gate(a, "redact")
    assert a.status == "refused"


def test_verification_stats_report_pre_and_post_gate():
    a = Answer(question="q", status="answered", claims=[
        make_claim("Revenue was Rs. 1,23,456 crore.", "x", "grounded"),
        make_claim("Margin was 40%.", "x", "ungrounded")])
    a.claims[0].numerals_total = 1
    a.claims[1].numerals_total, a.claims[1].numerals_ungrounded = 1, 1
    apply_gate(a, "redact")
    s = verification_stats([a])
    assert s["ungrounded_rate_pre_gate"] == 0.5
    assert s["ungrounded_rate_post_gate"] == 0.0
    assert s["claim_retention"] == 0.5      # the price of the reduction


def test_number_verification_separates_scopes():
    v = verify_numbers("Revenue grew 12.4% to Rs. 1,23,456 crore.",
                       "Revenue stood at Rs. 1,23,456 crore against Rs. 1,09,837 crore.")
    assert v.quoted == 1 and v.derived == 1 and v.ungrounded == 0


# --------------------------------------------------------------------------- #
# Metrics
# --------------------------------------------------------------------------- #

def test_retrieval_metrics():
    ranked, rel = ["a", "b", "c", "d"], {"c", "e"}
    assert recall_at_k(ranked, rel, 3) == 0.5
    assert mrr(ranked, rel) == pytest.approx(1 / 3)
    assert 0 < ndcg_at_k(ranked, rel, 4) < 1


def test_kappa_corrects_for_chance():
    """Four labels, skewed distribution: a judge that always says CORRECT scores
    high raw agreement and must score kappa 0."""
    human = ["CORRECT"] * 7 + ["INCORRECT"] * 3
    lazy = ["CORRECT"] * 10
    assert sum(h == l for h, l in zip(human, lazy)) / 10 == 0.7
    assert cohens_kappa(human, lazy) == pytest.approx(0.0, abs=1e-9)


def test_agreement_reports_confusion_and_intervals():
    h = {f"i{i}": ("CORRECT" if i % 2 else "PARTIAL") for i in range(12)}
    j = dict(h)
    j["i0"] = "INCORRECT"
    a = agreement(h, j)
    assert a.n == 12 and a.raw == pytest.approx(11 / 12, abs=1e-4)
    assert a.kappa_ci[0] <= a.kappa <= a.kappa_ci[1]
    assert a.matrix["PARTIAL"]["INCORRECT"] == 1


def test_split_is_deterministic():
    ids = [f"i{i}" for i in range(20)]
    assert split_items(ids, seed=7) == split_items(ids, seed=7)
    assert set(split_items(ids)[0]) & set(split_items(ids)[1]) == set()


def test_abstention_metrics_are_two_sided():
    """Refuse everything and correct-refusal is 1.0 — false-refusal is the column
    that stops that from reading as success."""
    y_true = [False] * 5 + [True] * 5
    m = prf(y_true, [True] * 10)
    assert m["recall"] == 1.0 and m["precision"] == 0.5


def test_bootstrap_interval_brackets_the_point():
    point, lo, hi = bootstrap_ci([1.0, 0.0, 1.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    assert lo <= point <= hi


# --------------------------------------------------------------------------- #
# Speaker attribution
# --------------------------------------------------------------------------- #

def test_document_furniture_is_not_a_speaker():
    """All three of these were emitted as speaker names by a real run over Indian
    transcripts. 'Meeting Audio:' and 'CIN:' are page furniture; putting them in a
    citation makes the citation lie about who spoke."""
    from ticker.ingest.segment import valid_speaker
    for junk in ["Meeting Audio", "CIN", "ISIN", "Transcript", "Conference Call",
                 "Safe Harbour", "Total Revenue", "Page", "Date", "NSE",
                 "Registered Office", "Q4 2026", "a lowercase thing"]:
        assert not valid_speaker(junk), f"{junk!r} accepted as a speaker"


def test_real_names_and_roles_survive():
    from ticker.ingest.segment import valid_speaker
    for name in ["Rohan Malhotra", "Priya Nair", "Mukesh D. Ambani",
                 "Moderator", "Operator", "K Krithivasan"]:
        assert valid_speaker(name), f"{name!r} rejected"


def test_junk_speaker_does_not_overwrite_the_real_one():
    bs = blocks(
        (1, "paragraph", "Rohan Malhotra: Revenue was Rs. 100 crore this quarter."),
        (1, "paragraph", "Meeting Audio: recording resumed after the break."),
        (1, "paragraph", "Margins improved on lower input costs."),
    )
    out = segment(bs, "earnings_call", ["Rohan Malhotra"])
    assert out[1].speaker == "Rohan Malhotra"
    assert out[2].speaker == "Rohan Malhotra"
    # the junk line keeps its text rather than being eaten as a speaker prefix
    assert "recording resumed" in out[1].text


def test_qa_chunk_is_attributed_to_the_answerer():
    """An analyst asks; management answers; both land in one chunk. The citation
    must name the person who made the statement, not the one who asked for it."""
    bs = segment(blocks(
        (2, "paragraph", "We will now begin the question-and-answer session."),
        (2, "paragraph", "Nitin Aggarwal: What are credit costs running at?"),
        (2, "paragraph", "Ashok Vaswani: We ended Q4 at 39 basis points."),
    ), "earnings_call", ["Ashok Vaswani"])
    chunks = chunk_document(bs, META, min_tokens=5)
    pair = [c for c in chunks if "39 basis points" in c.text][0]
    assert pair.speaker == "Ashok Vaswani", f"attributed to {pair.speaker!r}"
    assert pair.role == "management"
    assert "Nitin Aggarwal" in pair.text          # the questioner is still named


# --------------------------------------------------------------------------- #
# Pipeline errors must never be mistaken for model failures
# --------------------------------------------------------------------------- #

def test_error_answer_never_renders_as_empty_text():
    """The bug that made a whole evaluation run look like 15 wrong answers: an
    errored Answer joined an empty claim list to "", which a human grader reads
    as the model having said nothing."""
    from ticker.models import Answer
    a = Answer(question="q", status="error",
               refusal_reason="openai call failed: truncated tool arguments")
    assert a.to_text().startswith("[SYSTEM ERROR")
    assert "truncated" in a.to_text()


def test_answered_with_no_claims_is_labelled_not_blank():
    from ticker.models import Answer
    assert Answer(question="q", status="answered").to_text().startswith("[empty answer")


def test_truncated_tool_arguments_retry_instead_of_raising():
    """OpenAI truncates tool-call arguments mid-JSON when the completion budget
    runs out. Short refusals always fit; multi-claim answers with verbatim quotes
    do not — so this failed exactly on the answerable questions."""
    import json as _json
    import types as _types
    import os as _os
    from ticker.llm.client import LLMClient

    payload = _json.dumps({"answerable": True, "reason_if_not": "", "claims": [
        {"text": f"Claim {i}", "chunk_id": f"d#c{i}", "quote": "a long span " * 30}
        for i in range(5)]})
    budgets = []

    class Completions:
        def create(self, **kw):
            b = kw.get("max_completion_tokens") or kw.get("max_tokens")
            budgets.append(b)
            need = len(payload) // 4
            args = payload if need <= b else payload[:b * 4]      # cut mid-JSON
            msg = _types.SimpleNamespace(
                tool_calls=[_types.SimpleNamespace(
                    function=_types.SimpleNamespace(name="emit", arguments=args))],
                content=None)
            return _types.SimpleNamespace(
                choices=[_types.SimpleNamespace(
                    message=msg, finish_reason="stop" if need <= b else "length")],
                usage=_types.SimpleNamespace(prompt_tokens=100, completion_tokens=b))

    _os.environ.setdefault("OPENAI_API_KEY", "sk-test")
    c = LLMClient(provider="openai", cache_dir="/tmp/ticker-test-cache")
    c._client = _types.SimpleNamespace(chat=_types.SimpleNamespace(completions=Completions()))
    data = c.complete_json("s", "u", {"type": "object"}, model="m",
                           max_tokens=200, use_cache=False)
    assert len(data["claims"]) == 5
    assert len(budgets) > 1 and budgets == sorted(budgets)   # doubled until it fit


def test_errors_are_not_counted_as_refusals():
    """An error scored as a refusal makes a broken pipeline look like a cautious
    system: correct-refusal goes up on unanswerable items and false-refusal goes
    up on answerable ones, both for the wrong reason."""
    from evalkit.types import EvalItem, Record, SystemOutput
    from ticker.evaluate import abstention_metrics

    recs = [
        Record(EvalItem("a1", "q", answerable=True),
               SystemOutput("a1", "an answer", refused=False)),
        Record(EvalItem("a2", "q", answerable=True),
               SystemOutput("a2", "", refused=False, error="generation failed")),
        Record(EvalItem("u1", "q", answerable=False, suite="refusal"),
               SystemOutput("u1", "[no answer]", refused=True)),
    ]
    m = abstention_metrics(recs)
    assert m["errors_excluded"] == 1
    assert m["n_answerable"] == 1          # the errored item is not counted
    assert m["false_refusal_rate"] == 0.0  # and does not inflate false refusals
    assert m["correct_refusal_rate"] == 1.0
