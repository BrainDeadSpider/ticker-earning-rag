"""Blocks -> Blocks, with `section`, `speaker` and `role` filled in.

An earnings call is not flat prose. It has two halves with completely different
evidential weight: prepared remarks (scripted, management, rehearsed) and Q&A
(unscripted, adversarial, where the interesting admissions live). And every
sentence has an owner.

That matters for retrieval and it matters for citation. "Margins will recover
next quarter" is a forecast if a CFO said it and a *question* if an analyst
asked it, and a citation that cannot tell you which is worse than no citation.
So attribution is resolved at ingest, stored on the chunk, and printed in the
answer.
"""

from __future__ import annotations

import re

from ..models import Block

# "Mukesh D. Ambani:"  /  "MODERATOR:"  /  "Sandeep Rao — Kotak Securities:"
SPEAKER_RE = re.compile(
    r"^\s*(?P<name>[A-Z][A-Za-z.'\-]*(?:\s+[A-Z][A-Za-z.'\-]*){0,4})"
    r"(?:\s*[-\u2013\u2014,]\s*(?P<affil>[A-Za-z&.,'\- ]{2,60}?))?"
    r"\s*:\s+(?P<rest>\S.*)$",
    re.DOTALL,
)

OPERATOR_RE = re.compile(r"^(moderator|operator|host)$", re.IGNORECASE)

# Words that mean the "Name:" pattern matched a document artefact, not a person.
# Every one of these came from a real transcript: page furniture, registration
# headers, and audio-tooling boilerplate all sit at the start of a line and end
# in a colon, which is exactly the shape of a speaker turn.
NON_SPEAKER = {
    "meeting", "audio", "video", "transcript", "recording", "page", "call",
    "conference", "earnings", "date", "time", "venue", "duration", "note",
    "notes", "disclaimer", "safe", "harbour", "harbor", "management",
    "participants", "analyst", "analysts", "company", "limited", "ltd", "inc",
    "corporation", "cin", "isin", "bse", "nse", "sebi", "email", "website",
    "tel", "phone", "fax", "address", "registered", "office", "attendees",
    "present", "chairperson", "subject", "ref", "regards", "thank", "thanks",
    "question", "answer", "session", "slide", "exhibit", "table", "figure",
    "source", "total", "revenue", "ebitda", "profit", "income", "expenses",
}

# Acronym headers (CIN, ISIN, NSE) read as a capitalised one-word "name".
ACRONYM_RE = re.compile(r"^[A-Z]{2,6}$")


def valid_speaker(name: str) -> bool:
    """Does this look like a person, rather than page furniture?

    Deliberately conservative. A wrong speaker label is worse than none: it puts
    a named human behind a sentence they did not say, inside a citation that is
    the entire point of the system. When this returns False the line is kept as
    ordinary text and the previous attribution is left alone."""
    name = name.strip()
    if not (3 <= len(name) <= 40) or any(ch.isdigit() for ch in name):
        return False
    words = name.split()
    if not (1 <= len(words) <= 4):
        return False
    if ACRONYM_RE.match(name):
        return False
    if any(w.lower().strip(".,'") in NON_SPEAKER for w in words):
        return False
    # A real name is capitalised words, and a single word is only plausible as a
    # speaker when it is a role we recognise (Moderator, Operator, Host).
    if not all(w[:1].isupper() for w in words):
        return False
    if len(words) == 1 and not OPERATOR_RE.match(name):
        return False
    return True

QA_START_RE = re.compile(
    r"question[\s\-]and[\s\-]answer|^\s*q\s*&\s*a\b|we will now begin the question",
    re.IGNORECASE)
PREPARED_RE = re.compile(
    r"prepared remarks|management (?:discussion|commentary)|opening remarks",
    re.IGNORECASE)
HANDOFF_RE = re.compile(
    r"(?:question|next question).{0,40}?from (?:the )?(?:line of )?(?P<who>[A-Z][\w.'\- ]{2,40})",
    re.IGNORECASE)

# MD&A / annual-report headings: numbered, title-case, or shouty.
HEADING_RE = re.compile(
    r"^(?:\d+(?:\.\d+)*\s+)?[A-Z][A-Za-z&,'()\-\u2013 ]{3,70}$")

MAX_HEADING_WORDS = 10


def _looks_like_heading(text: str) -> bool:
    if "\n" in text or len(text) > 80:
        return False
    words = text.split()
    if not (1 < len(words) <= MAX_HEADING_WORDS):
        return False
    if text.rstrip().endswith((".", ",", ";", "?")):
        return False
    caps = sum(1 for w in words if w[:1].isupper())
    return bool(HEADING_RE.match(text.strip())) and caps >= max(2, len(words) - 2)


def segment(blocks: list[Block], doc_type: str,
            management: list[str] | None = None) -> list[Block]:
    management = [m.lower() for m in (management or [])]
    is_call = doc_type == "earnings_call"

    section = "Prepared Remarks" if is_call else "Front Matter"
    speaker: str | None = None
    role: str | None = None
    in_qa = False
    expect_analyst = False
    seen_before_qa: set[str] = set()

    out: list[Block] = []
    for b in blocks:
        text = b.text

        if b.kind == "table":
            b.section, b.speaker, b.role = section, speaker, role
            out.append(b)
            continue

        if is_call:
            if not in_qa and QA_START_RE.search(text):
                in_qa, section = True, "Q&A"
            elif not in_qa and PREPARED_RE.search(text):
                section = "Prepared Remarks"
        elif _looks_like_heading(text):
            section = text.strip()
            b.kind = "heading"

        m = SPEAKER_RE.match(text) if is_call else None
        if m:
            name = m.group("name").strip()
            if valid_speaker(name):
                speaker = name
                low = name.lower()
                if OPERATOR_RE.match(low):
                    role = "operator"
                elif any(mn in low or low in mn for mn in management):
                    role = "management"
                elif not in_qa:
                    role = "management"
                    seen_before_qa.add(low)
                elif expect_analyst or low not in seen_before_qa:
                    role = "analyst"
                else:
                    role = "management"
                expect_analyst = False
                text = m.group("rest").strip()
                if m.group("affil") and role == "analyst":
                    speaker = f"{name} ({m.group('affil').strip()})"

        if role == "operator" and HANDOFF_RE.search(text):
            expect_analyst = True

        b.text = text
        b.section, b.speaker, b.role = section, speaker, role
        out.append(b)

    return out
