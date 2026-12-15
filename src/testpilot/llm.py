"""LLM test generation via LangChain structured output."""

from __future__ import annotations

import ast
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
- Return `imports` (every import the tests need, including `import pytest` and the code under test,
  imported exactly as instructed) and `tests`: 3-8 distinct top-level `def test_...` functions
  (no test classes), each a complete piece of source code. Never repeat a test with new values.
- Target the lines/branches marked NOT COVERED, then edge cases: empty/None inputs, boundaries,
  invalid input raising errors (use pytest.raises), and typical values.
- Derive every expected value by reading the source carefully; never guess.
- Tests must be deterministic and hermetic: no network, no sleeping, seed any randomness,
  write files only under pytest's `tmp_path`.
- Do not redefine or monkeypatch the function under test itself; mock only external dependencies.
- Each test checks one behaviour and has a descriptive name."""

FIX = """These tests were run and some FAILED. Return the corrected imports and tests.
For each failing test: if the expectation was wrong, fix it by re-reading the source; if the test
cannot work without external services, delete it. Keep the passing tests unchanged.

Current module:
```python
{code}
```

Failures:
{failures}"""


class GeneratedTests(BaseModel):
    # A bounded list (JSON-schema maxItems, enforced by constrained decoding) stops small models
    # from looping out near-duplicate tests until they hit the token limit.
    imports: str = Field(description="Import statements for the test module")
    tests: list[str] = Field(max_length=8, description="3-8 complete `def test_...` functions, one per item")

    def _valid(self) -> list[str]:
        out = []
        for t in self.tests:
            t = strip_fences(t).strip()
            try:
                ast.parse(t)
                out.append(t)
            except SyntaxError:  # one malformed test must not take the whole module down
                pass
        return out

    @property
    def code(self) -> str:
        return "\n\n\n".join([self.imports.strip(), *self._valid()]) + "\n"

    @property
    def invalid(self) -> int:
        return len(self.tests) - len(self._valid())


@dataclass
class LLMResult:
    code: str
    tokens_in: int = 0
    tokens_out: int = 0
    seconds: float = 0.0
    invalid: int = 0  # tests dropped because they were not valid Python


class Generator(Protocol):
    def generate(self, ctx: Context) -> LLMResult: ...
    def fix(self, ctx: Context, code: str, failures: dict[str, str]) -> LLMResult: ...


def strip_fences(code: str) -> str:
    m = re.search(r"```(?:python)?\n(.*?)```", code, re.S)
    return (m[1] if m else code).strip() + "\n"


JSON_STR = r'"((?:[^"\\]|\\.)*)"'


def salvage(raw: str) -> GeneratedTests | None:
    """Recover imports + every complete test from a JSON reply cut off mid-way (e.g. max tokens hit)."""
    imports = re.search(r'"imports"\s*:\s*' + JSON_STR, raw)
    tests = re.search(r'"tests"\s*:\s*\[', raw)
    if not (imports and tests):
        return None
    try:  # an unterminated last string simply doesn't match JSON_STR, so it is dropped
        items = [json.loads(f'"{s}"') for s in re.findall(JSON_STR, raw[tests.end():])]
        return GeneratedTests(imports=json.loads(f'"{imports[1]}"'), tests=items[:8]) if items else None
    except json.JSONDecodeError:
        return None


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
        raw = out["raw"].content
        # truncated/invalid JSON: keep what is complete; "" makes the feedback round retry
        parsed = out["parsed"] or salvage(raw if isinstance(raw, str) else str(raw))
        return LLMResult(parsed.code if parsed else "", usage.get("input_tokens", 0),
                         usage.get("output_tokens", 0), seconds, parsed.invalid if parsed else 0)

    def generate(self, ctx: Context) -> LLMResult:
        return self._ask(ctx.render())

    def fix(self, ctx: Context, code: str, failures: dict[str, str]) -> LLMResult:
        fails = "\n\n".join(f"### {name}\n{msg}" for name, msg in failures.items())[:6000]
        return self._ask(ctx.render() + "\n\n" + FIX.format(code=code, failures=fails))
