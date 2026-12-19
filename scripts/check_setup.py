"""Pre-flight check. Run this before anything else:  python scripts/check_setup.py

Every failure below is one someone actually hits on a fresh machine, and each one
prints the fix rather than a traceback. Exit code 0 means you are clear to run
`ticker ingest`.
"""

from __future__ import annotations

import os
import sys

OK, BAD, WARN = "[ OK ]", "[FAIL]", "[warn]"
problems: list[str] = []
warnings_: list[str] = []


def check(label: str, ok: bool, fix: str = "", warn_only: bool = False) -> bool:
    tag = OK if ok else (WARN if warn_only else BAD)
    print(f"{tag} {label}")
    if not ok:
        print(f"       -> {fix}")
        (warnings_ if warn_only else problems).append(label)
    return ok


print("\nTICKER setup check\n" + "-" * 60)

# --- Python -----------------------------------------------------------------
v = sys.version_info
check(f"Python {v.major}.{v.minor}.{v.micro}", v >= (3, 10),
      "Install Python 3.11 or 3.12 from python.org. Tick 'Add python.exe to PATH'.")

in_venv = sys.prefix != getattr(sys, "base_prefix", sys.prefix)
check("running inside a virtual environment", in_venv,
      "Create one:  python -m venv .venv   then  .venv\\Scripts\\Activate.ps1",
      warn_only=True)

# --- Packages ---------------------------------------------------------------
for mod, pkg, needed in [
    ("pdfplumber", "pdfplumber", True),
    ("pypdf", "pypdf", True),
    ("numpy", "numpy", True),
    ("sklearn", "scikit-learn", True),
    ("yaml", "PyYAML", True),
    ("rich", "rich", True),
    ("pytest", "pytest", True),
    ("reportlab", "reportlab", True),
    ("openai", "openai", False),
    ("anthropic", "anthropic", False),
    ("sentence_transformers", "sentence-transformers", False),
]:
    try:
        __import__(mod)
        found = True
    except Exception:
        found = False
    if needed:
        check(f"package {pkg}", found, 'Run:  pip install -e ".[llm,dev]"')
    else:
        note = ("needed only for real model calls; --provider mock works without it"
                if mod in ("anthropic", "openai")
                else "optional; the tfidf-svd encoder is used instead")
        check(f"package {pkg} (optional)", found, note, warn_only=True)

# --- The project itself -----------------------------------------------------
try:
    import ticker as _t
    import evalkit as _e
    installed = True
except Exception as e:                                          # noqa: BLE001
    installed = False
    _err = e
check("ticker + evalkit importable", installed,
      'Run from the project folder:  pip install -e ".[llm,dev]"')

try:
    from ticker.cli import main            # noqa: F401
    cli_ok = True
except Exception:
    cli_ok = False
check("`ticker` command available", cli_ok,
      'Reinstall:  pip install -e ".[llm,dev]"  (and reopen the terminal)')

# --- Working directory ------------------------------------------------------
here_ok = os.path.exists("config.yaml") and os.path.isdir("evalset")
check("running from the project folder", here_ok,
      "cd into the folder that contains config.yaml, then run this again.")

# --- API key ----------------------------------------------------------------
oai = os.environ.get("OPENAI_API_KEY", "")
ant = os.environ.get("ANTHROPIC_API_KEY", "")
which = " / ".join(n for n, v in (("OPENAI", oai), ("ANTHROPIC", ant)) if v) or "none"
check(f"an API key is set ({which})", bool(oai or ant),
      'PowerShell:  $env:OPENAI_API_KEY = "sk-..."   '
      'or  $env:ANTHROPIC_API_KEY = "sk-ant-..."   '
      "(without either, use --provider mock)", warn_only=True)

try:
    import yaml as _y
    _cfg = _y.safe_load(open("config.yaml")) if os.path.exists("config.yaml") else {}
    _prov = (_cfg.get("generation") or {}).get("provider", "anthropic")
    _have = {"openai": bool(oai), "anthropic": bool(ant), "mock": True}.get(_prov, False)
    check(f"config.yaml generation.provider = {_prov!r} matches an available key",
          _have,
          f"Either set the {_prov} key, or edit config.yaml to the provider you "
          f"have. Run `ticker models` to see valid model ids.", warn_only=True)
except Exception:
    pass

# --- Corpus -----------------------------------------------------------------
raw = "data/raw"
pdfs = [f for f in os.listdir(raw) if f.lower().endswith(".pdf")] if os.path.isdir(raw) else []
check(f"PDFs in data/raw ({len(pdfs)} found)", len(pdfs) > 0,
      "Download 10-15 earnings-call transcripts into data\\raw (see docs/WINDOWS.md)",
      warn_only=True)
check("data/manifest.yaml exists", os.path.exists("data/manifest.yaml"),
      "copy data\\manifest.example.yaml data\\manifest.yaml   then edit it",
      warn_only=True)

# --- Live smoke test --------------------------------------------------------
if installed and here_ok:
    try:
        from ticker.numerics import check_derivation, extract, match_numeral
        src = extract("Revenue stood at Rs. 1,23,456 crore against Rs. 1,09,837 crore.")
        good = [n for n in extract("Rs. 1,23,456 crore") if n.kind != "period"][0]
        fake = [n for n in extract("Rs. 1,23,459 crore") if n.kind != "period"][0]
        grew = [n for n in extract("12.4%") if n.kind != "period"][0]
        works = (match_numeral(good, src).matched
                 and not match_numeral(fake, src).matched
                 and not check_derivation(fake, src).found
                 and check_derivation(grew, src).found)
        check("verifier smoke test (grounds real figures, catches fake ones)", works,
              "Something is wrong with the install; run: python -m pytest tests -q")
    except Exception as e:                                      # noqa: BLE001
        check("verifier smoke test", False, f"{type(e).__name__}: {e}")

# --- Verdict ----------------------------------------------------------------
print("-" * 60)
if problems:
    print(f"\n{len(problems)} problem(s) must be fixed:")
    for p in problems:
        print(f"  - {p}")
    sys.exit(1)

print("\nAll required checks passed.")
if warnings_:
    print("Optional items not yet done (fine for now):")
    for w in warnings_:
        print(f"  - {w}")
print("\nNext:  python -m pytest tests -q")
sys.exit(0)
