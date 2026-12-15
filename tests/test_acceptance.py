import hashlib
from pathlib import Path

import pytest

from testpilot import pipeline
from testpilot.config import Config
from testpilot.context import Context
from testpilot.llm import LLMResult
from testpilot.pipeline import classify, prune
from testpilot.sandbox import Outcome

P, F, S = Outcome("passed"), Outcome("failed", "boom"), Outcome("skipped")


def test_classify_requires_three_passes_and_flags_flaky():
    runs = [
        {"t_ok": P, "t_bad": F, "t_flaky": P, "t_skip": S},
        {"t_ok": P, "t_bad": F, "t_flaky": F, "t_skip": S},
        {"t_ok": P, "t_bad": F, "t_flaky": P, "t_skip": S},
    ]
    passed, failed, flaky = classify(runs)
    assert passed == ["t_ok"]
    assert failed == {"t_bad": "boom"}
    assert flaky == ["t_flaky"]


def test_classify_treats_missing_from_a_run_as_failure():
    passed, failed, flaky = classify([{"t": P}, {}, {"t": P}])  # e.g. run 2 timed out
    assert (passed, failed, flaky) == ([], {}, ["t"])


def test_prune_keeps_helpers_and_selected_tests():
    code = "import os\n\nHELPER = 1\n\ndef test_a():\n    pass\n\ndef test_b():\n    pass\n\nclass TestC:\n    pass\n"
    out = prune(code, {"test_b"})
    assert "import os" in out and "HELPER = 1" in out and "def test_b" in out
    assert "test_a" not in out and "TestC" not in out


GOOD = "def test_zero_divisor():\n    assert safe_div(1, 0) is None\n"
WRONG = "def test_division():\n    assert safe_div(4, 2) == 3\n"
RIGHT = "def test_division():\n    assert safe_div(4, 2) == 2\n"
REDUNDANT = "def test_zero_again():\n    assert safe_div(5, 0) is None\n"
FLAKY = """def test_flaky():
    p = pathlib.Path({counter!r})
    n = int(p.read_text()) if p.exists() else 0
    p.write_text(str(n + 1))
    assert n % 2 == 0
"""


class FakeGenerator:
    """Scripted LLM: one good, one wrong, one flaky and one redundant test; the fix repairs the wrong one."""

    def __init__(self, counter: Path):
        head = "import pathlib\nfrom calc.ops import safe_div\n\n"
        flaky = FLAKY.format(counter=str(counter))
        self.first = head + "\n".join([GOOD, WRONG, flaky, REDUNDANT])
        self.fixed = head + "\n".join([GOOD, RIGHT, flaky, REDUNDANT])
        self.fix_failures: dict[str, str] = {}

    def generate(self, ctx: Context) -> LLMResult:
        assert ctx.function.qualname == "safe_div"
        return LLMResult(self.first, tokens_in=100, tokens_out=50, seconds=1.0)

    def fix(self, ctx: Context, code: str, failures: dict[str, str]) -> LLMResult:
        self.fix_failures = failures
        return LLMResult(self.fixed, tokens_in=120, tokens_out=60, seconds=1.0)


def _digest(root: Path) -> dict[str, str]:
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def test_pipeline_accepts_only_stable_coverage_raising_tests(tinyrepo: Path, tmp_path: Path):
    before = _digest(tinyrepo)
    gen = FakeGenerator(tmp_path / "counter")
    report = pipeline.run(tinyrepo, Config(model="fake"), lambda: gen, target="calc/ops.py::safe_div")

    [res] = report.targets
    assert res.error is None
    assert set(gen.fix_failures) == {"test_division"} and "assert 2.0 == 3" in gen.fix_failures["test_division"]
    assert (res.generated, res.accepted, res.flaky, res.failed, res.redundant) == (4, 2, 1, 0, 1)
    assert res.fixed
    assert (res.tokens_in, res.tokens_out) == (220, 110)
    assert res.lines_gained == 3 and res.branches_gained == 2  # lines 20-22, both arcs of `if b == 0`

    out = tinyrepo / "tests" / "generated" / "test_calc_ops_safe_div.py"
    assert res.test_file == "tests/generated/test_calc_ops_safe_div.py"
    text = out.read_text()
    assert "test_zero_divisor" in text and "test_division" in text
    assert "test_flaky" not in text and "test_zero_again" not in text

    after = _digest(tinyrepo)  # only the new test file was added; nothing else touched
    assert set(after) - set(before) == {"tests/generated/test_calc_ops_safe_div.py"}
    assert all(after[k] == v for k, v in before.items())

    assert report.line_after > report.line_before and report.branch_after > report.branch_before
    md = report.to_markdown()
    assert "2 accepted / 4 generated (50%)" in md and "1 flaky rejected" in md


def test_pipeline_records_llm_errors_and_continues(tinyrepo: Path):
    class Broken:
        def generate(self, ctx: Context) -> LLMResult:
            raise RuntimeError("quota exceeded")

        def fix(self, ctx: Context, code: str, failures: dict[str, str]) -> LLMResult:
            raise AssertionError

    report = pipeline.run(tinyrepo, Config(model="fake"), Broken, max_n=2)
    assert [t.error for t in report.targets] == ["RuntimeError: quota exceeded"] * 2
    assert not (tinyrepo / "tests" / "generated").exists()
    assert report.line_after == report.line_before


def test_write_test_refuses_paths_outside_generated_dir(tmp_path: Path):
    with pytest.raises(RuntimeError):
        pipeline.write_test(tmp_path, "tests/generated/../../src/evil.py", "x = 1\n")


def test_pr_mode_targets_only_changed_functions(tinyrepo: Path):
    import git

    repo = git.Repo.init(tinyrepo, initial_branch="main")
    actor = git.Actor("t", "t@example.com")
    repo.index.add([p.relative_to(tinyrepo).as_posix() for p in tinyrepo.rglob("*.py")])
    repo.index.commit("init", author=actor, committer=actor)
    repo.git.checkout("-b", "feature")
    stats = tinyrepo / "calc" / "stats.py"
    stats.write_text(stats.read_text().replace("len(xs))", "len(xs) or 1)"))

    seen = []

    class Recorder:
        def generate(self, ctx: Context) -> LLMResult:
            seen.append(ctx.function.id)
            return LLMResult("")

        def fix(self, ctx: Context, code: str, failures: dict[str, str]) -> LLMResult:
            return LLMResult("")

    report = pipeline.run(tinyrepo, Config(model="fake"), Recorder, base="main")
    assert seen == ["calc/stats.py::mean"]
    assert report.targets[0].accepted == 0
