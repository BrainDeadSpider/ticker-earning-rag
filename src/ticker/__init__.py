"""TICKER — earnings-call RAG with verified citations and number grounding."""

__version__ = "1.1.0"
BUILD = "2026-08-14.4"


def build_info() -> dict:
    """Resolved paths of the modules that matter, so a file left in the wrong
    directory is visible immediately rather than three commands later. Hand-placing
    individual files into a package tree goes wrong quietly; this makes it loud."""
    import os
    from . import answer, cli, config, models, numerics
    from .llm import client
    from .retrieve import index
    from .verify import gate, numbers, quotes
    mods = {"ticker": __import__("ticker"), "cli": cli, "config": config,
            "models": models, "numerics": numerics, "answer": answer,
            "llm.client": client, "retrieve.index": index,
            "verify.numbers": numbers, "verify.quotes": quotes, "verify.gate": gate}
    return {"version": __version__, "build": BUILD,
            "modules": {k: os.path.abspath(m.__file__) for k, m in mods.items()},
            "adaptive_openai": hasattr(client.LLMClient("mock"), "_openai_state")}
