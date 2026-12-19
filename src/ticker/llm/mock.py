"""A deterministic stand-in for the model.

`extractive` behaves like a well-aligned RAG system: it lifts a sentence out of
the top excerpt verbatim and cites it. `hallucinating` does the same but bumps a
digit — which is exactly what a real model does when it is confident and wrong,
and it is the input the verifier's tests need in order to prove the verifier
works. If the number-grounding check cannot catch this, it cannot catch anything.
"""

from __future__ import annotations

import re

CHUNK_RE = re.compile(r"^\[(?P<cid>[^\]\s]+)\]\s*(?P<loc>.*?)$", re.MULTILINE)


def _excerpts(user: str) -> list[tuple[str, str]]:
    """Recover (chunk_id, body) pairs from the rendered context block."""
    out, cur_id, buf = [], None, []
    for line in user.splitlines():
        m = CHUNK_RE.match(line)
        if m and "#c" in m.group("cid"):
            if cur_id:
                out.append((cur_id, "\n".join(buf).strip()))
            cur_id, buf = m.group("cid"), []
        elif cur_id is not None:
            buf.append(line)
    if cur_id:
        out.append((cur_id, "\n".join(buf).strip()))
    return out


ABBREV = r"(?<!\bRs)(?<!\bMr)(?<!\bMs)(?<!\bDr)(?<!\bNo)(?<!\bLtd)(?<!\bInc)(?<!\bvs)"


def _sentences(text: str) -> list[str]:
    parts = re.split(ABBREV + r"(?<=[.!?])\s+(?=[A-Z(])", text.replace("\n", " "))
    return [p.strip() for p in parts if len(p.strip()) > 25]


def _perturb(s: str) -> str:
    def bump(m: re.Match) -> str:
        d = m.group(0)
        return d[:-1] + str((int(d[-1]) + 3) % 10)
    return re.sub(r"\d{3,}", bump, s, count=1)


def mock_respond(system: str, user: str, schema: dict, mode: str) -> dict:
    props = set(schema.get("properties", {}))

    # Judge-shaped request
    if "label" in props:
        answer_missing = "[no answer]" in user or "REFUSED" in user
        return {"label": "REFUSED" if answer_missing else "CORRECT",
                "reason": "mock judge: deterministic label"}

    excerpts = _excerpts(user)
    if not excerpts:
        return {"answerable": False, "reason_if_not": "no excerpts supplied",
                "claims": []}

    for cid, body in excerpts:
        for sent in _sentences(body):
            if re.search(r"\d", sent):
                text = _perturb(sent) if mode == "hallucinating" else sent
                return {"answerable": True, "reason_if_not": "",
                        "claims": [{"text": text, "chunk_id": cid, "quote": sent[:200]}]}

    cid, body = excerpts[0]
    sents = _sentences(body)
    if not sents:
        return {"answerable": False,
                "reason_if_not": "excerpts contain no usable statement",
                "claims": []}
    return {"answerable": True, "reason_if_not": "",
            "claims": [{"text": sents[0], "chunk_id": cid, "quote": sents[0][:200]}]}
