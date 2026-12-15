from testpilot.config import DEFAULT_EXCLUDE
from testpilot.context import build_context
from testpilot.discover import discover, list_files

from .conftest import FIXTURE


def _ctx(baseline_cov, qualname):
    fn = next(f for f in discover(FIXTURE, DEFAULT_EXCLUDE, baseline_cov) if f.qualname == qualname)
    files = [f for f in list_files(FIXTURE) if f.endswith(".py")]
    return build_context(FIXTURE, fn, files, DEFAULT_EXCLUDE)


def test_context_for_function_has_callers_and_uncovered_marks(baseline_cov):
    ctx = _ctx(baseline_cov, "safe_div")
    assert ctx.module == "calc.ops"
    assert ctx.import_line == "from calc.ops import safe_div"
    assert ctx.signature == "def safe_div(a, b)"
    assert ctx.callers == ["calc/stats.py:5: return safe_div(sum(xs), len(xs))"]
    assert "return None  # <-- NOT COVERED" in ctx.source
    assert ctx.existing_tests == []


def test_context_includes_docstring_and_existing_tests(baseline_cov):
    ctx = _ctx(baseline_cov, "clamp")
    assert ctx.docstring == "Clamp x into [lo, hi]."
    assert len(ctx.existing_tests) == 1 and "clamp(5, 0, 10)" in ctx.existing_tests[0]
    assert "BRANCH NOT COVERED" in ctx.source or "NOT COVERED" in ctx.source


def test_context_for_method_imports_class_and_shows_constructor(baseline_cov):
    ctx = _ctx(baseline_cov, "Stack.pop")
    assert ctx.import_line == "from calc.ops import Stack"
    assert ctx.class_context is not None
    assert "class Stack:" in ctx.class_context and "self.items = []" in ctx.class_context
    rendered = ctx.render()
    for part in ("Stack.pop", "from calc.ops import Stack", "def pop(self)", "Enclosing class"):
        assert part in rendered


def test_context_lists_repo_symbols_the_function_uses(baseline_cov):
    ctx = _ctx(baseline_cov, "mean")
    assert ctx.symbols == ["# from calc.ops\ndef safe_div(a, b)\n    ..."]
    assert "do not invent others" in ctx.render()
