"""LLM test generation via LangChain structured output."""

from __future__ import annotations

import json
import re
import time
from dataclasses import dataclass
from typing import Any, Protocol

from pydantic import BaseModel, Field

from .context import Context

PROVIDERS = {"gemini": "google_genai", "groq": "groq", "ollama": "ollama"}

SYSTEM = """You are an expert Python engineer writing pytest unit tests.
Rules:
- Return ONE complete pytest module: imports, then top-level `def test_...` functions (no test classes).
- Import the code under test exactly as instructed.
- Target the lines/branches marked NOT COVERED, then edge cases: empty/None inputs, boundaries,
  invalid input raising errors (use pytest.raises), and typical values.
- Derive every expected value by reading the source carefully; never guess.
- Tests must be deterministic and hermetic: no network, no sleeping, seed any randomness,
  write files only under pytest's `tmp_path`.
- Do not redefine or monkeypatch the function under test itself; mock only external dependencies.
- Prefer several small focused tests (3-8) with descriptive names over one large test."""

FIX = """These tests were run and some FAILED. Return the complete corrected module.
For each failing test: if the expectation was wrong, fix it by re-reading the source; if the test
cannot work without external services, delete it. Keep the passing tests unchanged.

Current module:
```python
{code}
```

Failures:
{failures}"""


class GeneratedTests(BaseModel):
    code: str = Field(description="Complete pytest module source code")
    notes: str = Field(default="", description="One sentence on what the tests cover")


@dataclass
class LLMResult:
    code: str
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0


class Generator(Protocol):
    def generate(self, ctx: Context) -> LLMResult: ...
    def fix(self, ctx: Context, code: str, failures: dict[str, str]) -> LLMResult: ...


def strip_fences(code: str) -> str:
    m = re.search(r"```(?:python)?\n(.*?)```", code, re.S)
    return (m[1] if m else code).strip() + "\n"


def salvage(raw: str) -> str:
    """Recover the complete test functions from a JSON reply cut off mid-`code` (e.g. max tokens hit)."""
    m = re.search(r'"code"\s*:\s*"', raw)
    if not m:
        return ""
    body = raw[m.end():]
    cuts = [body.rfind(marker) for marker in ("\\ndef test", "\\n@pytest", "\\nasync def test")]
    cut = max(cuts)
    if cut <= 0:
        return ""
    try:
        code: str = json.loads('"' + body[:cut] + '"')
    except json.JSONDecodeError:
        return ""
    return code.rstrip() + "\n"


class LangChainGenerator:
    def __init__(self, provider: str, model: str):
        if provider not in PROVIDERS:
            raise ValueError(f"provider must be one of {sorted(PROVIDERS)}, got {provider!r}")
        from langchain.chat_models import init_chat_model

        kwargs: dict[str, Any] = {"temperature": 0}
        if provider == "ollama":
            kwargs["num_ctx"] = 16384  # Ollama's default window silently truncates our prompts
            kwargs["num_predict"] = 1536  # small local models can loop forever in JSON mode
        llm = init_chat_model(model, model_provider=PROVIDERS[provider], **kwargs)
        self.chain = llm.with_structured_output(GeneratedTests, include_raw=True)

    def _ask(self, user: str) -> LLMResult:
        t0 = time.perf_counter()
        out: Any = self.chain.invoke([("system", SYSTEM), ("human", user)])
        seconds = time.perf_counter() - t0
        usage = getattr(out["raw"], "usage_metadata", None) or {}
        if out["parsed"] is not None:
            code = strip_fences(out["parsed"].code)
        else:  # truncated/invalid JSON: keep what is complete; "" makes the feedback round retry
            raw = out["raw"].content
            code = salvage(raw if isinstance(raw, str) else str(raw))
        return LLMResult(code, usage.get("input_tokens", 0), usage.get("output_tokens", 0), seconds)

    def generate(self, ctx: Context) -> LLMResult:
        return self._ask(ctx.render())

    def fix(self, ctx: Context, code: str, failures: dict[str, str]) -> LLMResult:
        fails = "\n\n".join(f"### {name}\n{msg}" for name, msg in failures.items())[:6000]
        return self._ask(ctx.render() + "\n\n" + FIX.format(code=code, failures=fails))
