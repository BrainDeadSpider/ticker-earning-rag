"""LLM access with a cache, a cost ledger and a mock provider.

Three things this buys, all of which showed up as problems before they were
features:

* **Cache.** Evaluation reruns are free and byte-identical. Without it, every
  tweak to a metric costs another full pass over the suite and the numbers drift
  between runs for reasons unrelated to the change.
* **Ledger.** "What does a query cost and how long does it take?" is a question
  every interviewer asks about a RAG system and almost nobody has instrumented.
  Tokens and latency are recorded per call and attributed per stage.
* **Provider-agnostic.** Anthropic and OpenAI behind one `complete_json` call, so
  the generator and the judge can come from *different vendors*. That is the
  strongest available answer to "isn't your judge grading its own output?" - not
  merely a different model, a different company's model.
* **Mock provider.** The entire pipeline — retrieval, generation, verification,
  gating, scoring — runs end-to-end with no API key. That is what makes the test
  suite meaningful rather than decorative.

Prices are per million tokens, verified against Anthropic's published pricing in
August 2026. They live in config, not in code comments, because they change.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import time
from dataclasses import dataclass, field, asdict

DEFAULT_PRICES = {          # USD per million tokens: (input, output)
    # Anthropic
    "claude-haiku-4-5-20251001": (1.00, 5.00),
    "claude-sonnet-5": (2.00, 10.00),
    "claude-opus-5": (5.00, 25.00),
    # OpenAI - verify against platform.openai.com/docs/pricing before quoting
    "gpt-5.6-luna": (0.20, 1.20),
    "gpt-5.6-terra": (2.00, 12.00),
    "gpt-5.6-sol": (5.00, 30.00),
    "gpt-4.1-mini": (0.40, 1.60),
    "gpt-4.1": (2.00, 8.00),
    # Google Gemini
    "gemini-2.5-flash": (0.15, 0.60),
    "gemini-2.5-pro": (1.25, 10.00),
    "gemini-3.6-flash": (0.15, 0.60),
    "gemini-3.8-flash": (0.15, 0.60),
    "gemini-3.8-pro": (1.25, 10.00),
    "mock": (0.0, 0.0),
}

PROVIDERS = ("anthropic", "openai", "gemini", "openai_compat", "mock")


@dataclass
class Call:
    model: str
    stage: str
    input_tokens: int
    output_tokens: int
    latency_ms: float
    cached: bool
    cost_usd: float


@dataclass
class Ledger:
    calls: list[Call] = field(default_factory=list)
    prices: dict = field(default_factory=dict)

    def add(self, c: Call) -> None:
        self.calls.append(c)

    @property
    def total_cost(self) -> float:
        return sum(c.cost_usd for c in self.calls)

    def summary(self, stage: str | None = None) -> dict:
        calls = [c for c in self.calls if stage is None or c.stage == stage]
        if not calls:
            return {"n": 0}
        lat = sorted(c.latency_ms for c in calls if not c.cached)
        def pct(p: float) -> float:
            if not lat:
                return 0.0
            return lat[min(len(lat) - 1, int(round(p * (len(lat) - 1))))]
        # Cache hits genuinely cost nothing, so `cost_usd` on a re-run reads
        # $0.00 — true, and useless as a "what does a query cost" figure. The
        # list-price column prices every call as if it were fresh, which is the
        # number to quote.
        listed = 0.0
        for c in calls:
            pin, pout = self.prices.get(c.model, (0.0, 0.0)) if hasattr(
                self, "prices") else (0.0, 0.0)
            listed += c.input_tokens / 1e6 * pin + c.output_tokens / 1e6 * pout
        return {
            "n": len(calls),
            "cache_hit_rate": round(sum(c.cached for c in calls) / len(calls), 3),
            "input_tokens": sum(c.input_tokens for c in calls),
            "output_tokens": sum(c.output_tokens for c in calls),
            "cost_usd": round(sum(c.cost_usd for c in calls), 6),
            "cost_usd_list": round(listed, 6),
            "cost_per_call_list": round(listed / len(calls), 6),
            "latency_p50_ms": round(pct(0.50), 1),
            "latency_p95_ms": round(pct(0.95), 1),
        }

    def reset(self) -> None:
        self.calls.clear()


def _extract_json(text: str) -> dict:
    """Models sometimes wrap JSON in prose or fences. Repair, don't crash."""
    text = text.strip()
    text = re.sub(r"^```(?:json)?|```$", "", text, flags=re.MULTILINE).strip()
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    start = text.find("{")
    depth, in_str, esc = 0, False, False
    for i in range(start, len(text)) if start >= 0 else []:
        ch = text[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return json.loads(text[start:i + 1])
    raise ValueError(f"no JSON object in model output: {text[:200]!r}")


class LLMClient:
    def __init__(self, provider: str = "anthropic", cache_dir: str = ".cache/llm",
                 prices: dict | None = None, max_retries: int = 4,
                 mock_mode: str = "extractive", base_url: str | None = None,
                 api_key: str | None = None):
        if provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {PROVIDERS}, got {provider!r}")
        self.provider = provider
        self._openai_state = {"token_param": "max_completion_tokens",
                              "send_temperature": True, "min_budget": 0,
                              "reasoning_effort": None}
        self.cache_dir = cache_dir
        self.prices = dict(DEFAULT_PRICES)
        if prices:
            self.prices.update({k: tuple(v) for k, v in prices.items()})
        self.max_retries = max_retries
        self.ledger = Ledger(prices=self.prices)
        self.mock_mode = mock_mode
        os.makedirs(cache_dir, exist_ok=True)
        self._client = None
        if provider == "anthropic":
            import anthropic
            self._client = anthropic.Anthropic(api_key=api_key) if api_key else anthropic.Anthropic()
        elif provider == "openai":
            import openai
            kwargs = {}
            if base_url:
                kwargs["base_url"] = base_url
            if api_key:
                kwargs["api_key"] = api_key
            self._client = openai.OpenAI(**kwargs)
        elif provider == "openai_compat":
            import openai
            self._client = openai.OpenAI(
                base_url=base_url or os.environ.get("OPENAI_COMPAT_BASE_URL", "http://localhost:11434/v1"),
                api_key=api_key or os.environ.get("OPENAI_COMPAT_API_KEY", "local"),
            )
        elif provider == "gemini":
            from google import genai
            key = api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")
            self._client = genai.Client(api_key=key) if key else genai.Client()

    # ---------------- cache ---------------- #

    def _key(self, payload: dict) -> str:
        blob = json.dumps(payload, sort_keys=True, ensure_ascii=False)
        return hashlib.sha256(blob.encode()).hexdigest()[:32]

    def _cache_path(self, key: str) -> str:
        return os.path.join(self.cache_dir, key + ".json")

    # ---------------- main entry ---------------- #

    def complete_json(self, system: str, user: str, schema: dict, *,
                      model: str, stage: str = "generate",
                      max_tokens: int = 1600, temperature: float = 0.0,
                      use_cache: bool = True) -> dict:
        payload = {"system": system, "user": user, "schema": schema,
                   "model": model, "max_tokens": max_tokens,
                   "temperature": temperature, "provider": self.provider,
                   "mock_mode": self.mock_mode}
        key = self._key(payload)
        path = self._cache_path(key)

        if use_cache and os.path.exists(path):
            with open(path) as fh:
                rec = json.load(fh)
            self.ledger.add(Call(model, stage, rec["input_tokens"],
                                 rec["output_tokens"], 0.0, True, 0.0))
            return rec["data"]

        t0 = time.perf_counter()
        if self.provider == "mock":
            data, tin, tout = self._mock(system, user, schema)
        elif self.provider in ("openai", "openai_compat"):
            data, tin, tout = self._openai(system, user, schema, model,
                                           max_tokens, temperature)
        elif self.provider == "gemini":
            data, tin, tout = self._gemini(system, user, schema, model,
                                           max_tokens, temperature)
        else:
            data, tin, tout = self._anthropic(system, user, schema, model,
                                              max_tokens, temperature)
        dt = (time.perf_counter() - t0) * 1000.0

        pin, pout = self.prices.get(model, (0.0, 0.0))
        cost = tin / 1e6 * pin + tout / 1e6 * pout
        self.ledger.add(Call(model, stage, tin, tout, dt, False, cost))

        if use_cache:
            with open(path, "w") as fh:
                json.dump({"data": data, "input_tokens": tin,
                           "output_tokens": tout, "model": model}, fh)
        return data

    # ---------------- providers ---------------- #

    def _anthropic(self, system, user, schema, model, max_tokens, temperature):
        """Tool-use is the reliable way to get a schema honoured; the prompt-and-
        parse path stays as a fallback for providers without it."""
        tool = {"name": "emit", "description": "Return the structured result.",
                "input_schema": schema}
        last = None
        for attempt in range(self.max_retries):
            try:
                r = self._client.messages.create(
                    model=model, max_tokens=max_tokens, temperature=temperature,
                    system=system, tools=[tool],
                    tool_choice={"type": "tool", "name": "emit"},
                    messages=[{"role": "user", "content": user}],
                )
                data = None
                for blk in r.content:
                    if getattr(blk, "type", "") == "tool_use":
                        data = blk.input
                        break
                if data is None:
                    text = "".join(getattr(b, "text", "") for b in r.content)
                    data = _extract_json(text)
                return data, r.usage.input_tokens, r.usage.output_tokens
            except Exception as e:                       # noqa: BLE001
                last = e
                if attempt == self.max_retries - 1:
                    break
                time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"anthropic call failed after retries: {last}")

    def _openai(self, system, user, schema, model, max_tokens, temperature):
        """Adaptive call, because the OpenAI parameter surface differs by model
        generation and there is no reliable way to tell from the model id.

        Three things vary and all three are discovered from the error, once, then
        remembered on the client so only the first call pays for probing:

        * `max_tokens` vs `max_completion_tokens`
        * whether `temperature` may be set at all (reasoning models pin it to 1)
        * whether `reasoning_effort` must be pinned to `none` (function tools and
          reasoning are mutually exclusive on /v1/chat/completions)
        * how big the budget has to be — reasoning tokens are billed against the
          completion budget and produce no visible output, so a budget that is
          fine for a chat model returns an empty message with
          `finish_reason="length"` and nothing to parse. Doubling on that signal
          is the fix; guessing a large default for everyone is not.
        """
        tool = {"type": "function",
                "function": {"name": "emit",
                             "description": "Return the structured result.",
                             "parameters": schema}}
        base = dict(model=model,
                    messages=[{"role": "system", "content": system},
                              {"role": "user", "content": user}],
                    tools=[tool],
                    tool_choice={"type": "function", "function": {"name": "emit"}})

        st = self._openai_state
        budget = max(max_tokens, st.get("min_budget", 0))
        tried: set[str] = {st["token_param"]}
        last: Exception | None = None

        for _ in range(8):
            kwargs = {st["token_param"]: budget}
            if st["send_temperature"]:
                kwargs["temperature"] = temperature
            if st["reasoning_effort"] is not None:
                kwargs["reasoning_effort"] = st["reasoning_effort"]
            try:
                r = self._client.chat.completions.create(**base, **kwargs)
            except Exception as e:                              # noqa: BLE001
                last = e
                msg = str(e).lower()
                sent = st["token_param"]
                # The API's message names BOTH parameters ("'max_tokens' is not
                # supported, use 'max_completion_tokens'"), so keying off which
                # name appears is ambiguous and can flip the wrong way. Key off
                # what we actually sent instead: if the complaint is about a token
                # parameter, the one we sent is the wrong one.
                if "not supported" in msg or "unsupported parameter" in msg:
                    if sent in msg and "token" in msg:
                        other = ("max_tokens" if sent == "max_completion_tokens"
                                 else "max_completion_tokens")
                        if other not in tried:
                            tried.add(other)
                            st["token_param"] = other
                            continue
                # Reasoning models refuse function tools on /v1/chat/completions
                # unless reasoning is switched off. For an extraction-and-cite
                # task that is the right setting anyway: we want faithful copying
                # out of the excerpt, not deliberation, and it is cheaper and
                # faster. Set explicitly rather than left to the model default,
                # which varies by model and changes between releases.
                if "reasoning_effort" in msg and st["reasoning_effort"] != "none":
                    st["reasoning_effort"] = "none"
                    continue
                if "temperature" in msg and st["send_temperature"]:
                    st["send_temperature"] = False
                    continue
                if any(k in msg for k in ("rate limit", "429", "overloaded",
                                          "timeout", "connection", "503", "502")):
                    time.sleep(2)
                    continue
                raise RuntimeError(f"openai call failed ({model}): {e}") from e

            choice = r.choices[0]
            calls = getattr(choice.message, "tool_calls", None)
            if calls:
                raw_args = calls[0].function.arguments or ""
                try:
                    data = json.loads(raw_args)
                except json.JSONDecodeError:
                    # The model ran out of completion budget PART WAY THROUGH the
                    # tool arguments, so the JSON is real but truncated. This is
                    # the failure mode that only shows up on long answers: a
                    # refusal is three short fields and always fits, while a
                    # multi-claim answer carrying verbatim quotes does not. An
                    # earlier version raised here, which surfaced as an answer
                    # that was silently EMPTY rather than as a budget problem —
                    # and an empty answer reads like a wrong answer.
                    if budget >= 32000:
                        raise RuntimeError(
                            f"{model} truncated its tool arguments even at a "
                            f"{budget}-token budget ({len(raw_args)} chars). "
                            f"Raise generation.max_tokens.") from None
                    budget *= 2
                    st["min_budget"] = budget
                    continue
                st["min_budget"] = budget
                return data, r.usage.prompt_tokens, r.usage.completion_tokens

            content = (choice.message.content or "").strip()
            if not content:
                # No tool call and no text. Almost always a reasoning model that
                # spent the entire completion budget on hidden reasoning tokens
                # (finish_reason='length'), which some responses do not set
                # reliably — so double on the empty result itself, not on the flag.
                if budget >= 32000:
                    raise RuntimeError(
                        f"{model} returned nothing at a {budget}-token budget "
                        f"(finish_reason={getattr(choice, 'finish_reason', '?')}). "
                        f"This is a reasoning model spending the whole budget "
                        f"before answering — raise generation.max_tokens, or pick "
                        f"a non-reasoning model in config.yaml.")
                budget *= 2
                st["min_budget"] = budget
                continue
            try:
                data = _extract_json(content)
            except ValueError:
                if budget < 32000:            # truncated text JSON, same cause
                    budget *= 2
                    st["min_budget"] = budget
                    continue
                raise
            st["min_budget"] = budget
            return data, r.usage.prompt_tokens, r.usage.completion_tokens

        raise RuntimeError(f"openai call failed after adapting ({model}): {last}")

    def _gemini(self, system, user, schema, model, max_tokens, temperature):
        """Google Gemini via official `google-genai` SDK with JSON schema output."""
        from google.genai import types
        last = None
        # Gemini 3.x models bill hidden thinking tokens against max_output_tokens
        budget = max(max_tokens, 4096)
        for attempt in range(self.max_retries):
            try:
                cfg = types.GenerateContentConfig(
                    system_instruction=system,
                    temperature=temperature,
                    max_output_tokens=budget,
                    response_mime_type="application/json",
                    response_json_schema=schema,
                )
                r = self._client.models.generate_content(
                    model=model,
                    contents=user,
                    config=cfg,
                )
                text = (getattr(r, "text", None) or "").strip()
                data = _extract_json(text)
                usage = getattr(r, "usage_metadata", None)
                tin = int(getattr(usage, "prompt_token_count", 0) or 0)
                tout = int(getattr(usage, "candidates_token_count", 0) or 0)
                return data, tin, tout
            except Exception as e:                               # noqa: BLE001
                last = e
                msg = str(e)
                if "no JSON" in msg and budget < 16384:
                    budget *= 2
                if attempt == self.max_retries - 1:
                    break
                if "429" in msg or "RESOURCE_EXHAUSTED" in msg:
                    m_delay = re.search(r"retry in (\d+(?:\.\d+)?)s", msg, re.IGNORECASE)
                    wait_s = min(float(m_delay.group(1)) + 2.0, 65.0) if m_delay else 30.0
                    time.sleep(wait_s)
                else:
                    time.sleep(min(2 ** attempt, 8))
        raise RuntimeError(f"gemini call failed after retries ({model}): {last}")

    def _mock(self, system, user, schema):
        """Deterministic stand-in.

        `extractive` copies a sentence out of the top excerpt — the behaviour a
        correct system should have. `hallucinating` perturbs a digit, which is
        how the verifier's own tests prove it catches what it claims to catch.
        """
        from .mock import mock_respond
        data = mock_respond(system, user, schema, self.mock_mode)
        return data, len(user) // 4, 120
