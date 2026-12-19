"""Blocks -> Chunks.

"Structure-aware" means four concrete rules, each of which exists because the
naive fixed-window chunker broke something specific:

1. **A table is never split and never merged with prose.** Half a table is a
   grid of numbers with no header row — the single most dangerous thing you can
   put in a retrieval context.
2. **A chunk never crosses a section boundary.** Prepared remarks and Q&A do not
   get stapled together; neither do two MD&A sections.
3. **A question is packed with the answer that follows it.** Retrieval on
   "why did margins fall?" surfaces the analyst's question; the answer lives in
   the *next* speaker turn. Splitting them means retrieval finds the question and
   the model has to invent the answer. This one change was worth more Recall@5
   than switching retrievers.
4. **Oversized turns are split with overlap, and the speaker header is repeated**
   on every piece, so attribution survives the split.

Token counting is deliberately a cheap character heuristic. The budget only has
to be approximately right, and the alternative is pinning a tokenizer that has
to match whatever model you route to this month.
"""

from __future__ import annotations

from ..models import Block, Chunk, DocMeta

CHARS_PER_TOKEN = 4.0


def est_tokens(text: str) -> int:
    return max(1, int(len(text) / CHARS_PER_TOKEN))


def _split_long(text: str, budget: int, overlap: int) -> list[str]:
    """Sentence-boundary split with overlap, for turns that exceed the budget."""
    max_chars = int(budget * CHARS_PER_TOKEN)
    ov_chars = int(overlap * CHARS_PER_TOKEN)
    if len(text) <= max_chars:
        return [text]

    sentences, buf = [], ""
    for piece in text.replace("\n", " \n").split(" "):
        buf += piece + " "
        if piece.endswith((".", "?", "!")) and len(buf) > 40:
            sentences.append(buf.strip())
            buf = ""
    if buf.strip():
        sentences.append(buf.strip())

    out, cur = [], ""
    for s in sentences:
        if cur and len(cur) + len(s) + 1 > max_chars:
            out.append(cur.strip())
            tail = cur[-ov_chars:] if ov_chars else ""
            cur = (tail + " ") if tail else ""
        cur += s + " "
    if cur.strip():
        out.append(cur.strip())
    return out or [text[:max_chars]]


def _header(meta: DocMeta, section: str | None, speaker: str | None,
            role: str | None, page: int) -> str:
    bits = [meta.company, meta.fiscal_period, meta.doc_type.replace("_", " ")]
    if section:
        bits.append(section)
    if speaker:
        bits.append(f"{speaker}" + (f" [{role}]" if role else ""))
    bits.append(f"p.{page}")
    return "[" + " | ".join(bits) + "]"


def chunk_document(blocks: list[Block], meta: DocMeta,
                   target_tokens: int = 420, max_tokens: int = 700,
                   overlap_tokens: int = 60, min_tokens: int = 30) -> list[Chunk]:
    chunks: list[Chunk] = []
    idx = 0

    def emit(text: str, pages: list[int], section, speaker, role, kind):
        nonlocal idx
        text = text.strip()
        if not text:
            return
        c = Chunk(
            chunk_id=Chunk.make_id(meta.doc_id, idx), doc_id=meta.doc_id, text=text,
            page_start=min(pages), page_end=max(pages), section=section,
            speaker=speaker, role=role, kind=kind, n_tokens=est_tokens(text),
            company=meta.company, ticker=meta.ticker,
            fiscal_period=meta.fiscal_period, doc_type=meta.doc_type,
            reporting_scale=meta.reporting_scale,
        )
        chunks.append(c)
        idx += 1

    buf: list[str] = []
    buf_pages: list[int] = []
    buf_key: tuple | None = None      # (section, speaker, role)
    buf_tokens = 0
    pending_question = False          # rule 3: hold an analyst turn open

    def flush():
        nonlocal buf, buf_pages, buf_key, buf_tokens, pending_question
        if buf and buf_key is not None:
            emit("\n\n".join(buf), buf_pages, buf_key[0], buf_key[1], buf_key[2], "prose")
        buf, buf_pages, buf_key, buf_tokens = [], [], None, 0
        pending_question = False

    for b in blocks:
        key = (b.section, b.speaker, b.role)

        if b.kind == "table":                                    # rule 1
            flush()
            emit(b.text, [b.page], b.section, b.speaker, b.role, "table")
            continue

        if b.kind == "heading":
            flush()
            buf, buf_pages, buf_key = [b.text], [b.page], key
            buf_tokens = est_tokens(b.text)
            continue

        t = est_tokens(b.text)

        section_changed = buf_key is not None and buf_key[0] != b.section
        speaker_changed = buf_key is not None and buf_key[1] != b.speaker
        # rule 3: an analyst question stays open for the reply that answers it
        keep_open = pending_question and b.role in ("management", None) \
            and not section_changed and buf_tokens + t <= max_tokens

        if section_changed or (speaker_changed and not keep_open) \
                or buf_tokens + t > target_tokens:
            if not keep_open:
                flush()

        if buf_key is None:
            buf_key = key

        if t > max_tokens:                                        # rule 4
            flush()
            for piece in _split_long(b.text, target_tokens, overlap_tokens):
                emit(piece, [b.page], b.section, b.speaker, b.role, "prose")
            continue

        if keep_open and buf:
            # The question and its answer now share a chunk (rule 3), so the
            # chunk needs one attribution. It has to be the ANSWERER: the
            # evidentiary content is the reply, and labelling the chunk with the
            # analyst who asked puts a sell-side name behind the company's own
            # statement. Both speakers stay named inline so nothing is lost.
            buf.append(f"{b.speaker or 'Response'}: {b.text}" if b.speaker else b.text)
            if b.speaker:
                buf_key = (buf_key[0], b.speaker, b.role)
        else:
            if b.role == "analyst" and b.speaker and not buf:
                buf.append(f"{b.speaker}: {b.text}")
            else:
                buf.append(b.text)
        buf_pages.append(b.page)
        buf_tokens += t
        pending_question = (b.role == "analyst")

    flush()
    return _merge_tiny(chunks, min_tokens=min_tokens, max_tokens=max_tokens)


def _merge_tiny(chunks: list[Chunk], min_tokens: int = 30,
                max_tokens: int = 700) -> list[Chunk]:
    """Absorb fragments — page headers, moderator handoffs, stray heading lines.

    A 6-token chunk is retrieval noise: it can win on BM25 by having almost no
    length to normalise against, and it carries no evidence when it does. Merging
    forward within the same section keeps the handoff attached to the question it
    introduces. Where a fragment has its own speaker, that speaker is written into
    the merged text so attribution survives the merge rather than being silently
    overwritten by the larger neighbour's.
    """
    if not chunks:
        return chunks
    out: list[Chunk] = []
    i = 0
    while i < len(chunks):
        c = chunks[i]
        while (c.n_tokens < min_tokens and i + 1 < len(chunks)
               and c.kind != "table" and chunks[i + 1].kind != "table"
               and chunks[i + 1].doc_id == c.doc_id
               and chunks[i + 1].section == c.section
               and c.n_tokens + chunks[i + 1].n_tokens <= max_tokens):
            nxt = chunks[i + 1]
            lead = f"{c.speaker}: " if (c.speaker and c.speaker != nxt.speaker) else ""
            merged_text = f"{lead}{c.text}\n\n{nxt.text}".strip()
            c = Chunk(
                chunk_id=c.chunk_id, doc_id=c.doc_id, text=merged_text,
                page_start=min(c.page_start, nxt.page_start),
                page_end=max(c.page_end, nxt.page_end),
                section=c.section,
                speaker=nxt.speaker if c.n_tokens < nxt.n_tokens else c.speaker,
                role=nxt.role if c.n_tokens < nxt.n_tokens else c.role,
                kind="prose", n_tokens=est_tokens(merged_text),
                company=c.company, ticker=c.ticker,
                fiscal_period=c.fiscal_period, doc_type=c.doc_type,
                reporting_scale=c.reporting_scale,
            )
            i += 1
        out.append(c)
        i += 1

    for idx, c in enumerate(out):           # ids must stay dense and ordered
        c.chunk_id = Chunk.make_id(c.doc_id, idx)
    return out


def search_text(c: Chunk) -> str:
    """What the index sees: metadata header + body.

    The header is *not* part of `Chunk.text`, on purpose. Quote verification
    checks the model's quote against `text` alone, so the model can never
    "quote" a header we generated ourselves and have it pass as source evidence.
    """
    meta_bits = [c.company, c.ticker, c.fiscal_period, c.doc_type.replace("_", " ")]
    if c.section:
        meta_bits.append(c.section)
    if c.speaker:
        meta_bits.append(c.speaker)
    return " ".join(meta_bits) + "\n" + c.text


def context_block(c: Chunk) -> str:
    """What the generator sees: an explicit id, a locator, then the text."""
    head = f"[{c.chunk_id}] {c.locator()}"
    return f"{head}\n{c.text}"
