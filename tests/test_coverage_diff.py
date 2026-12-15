from pathlib import Path

from testpilot.config import DEFAULT_EXCLUDE
from testpilot.coverage_diff import covered_by_test, greedy_gain, missing_pool, totals
from testpilot.sandbox import Sandbox

from .conftest import FIXTURE

COV = {
    "files": {
        "m.py": {"missing_lines": [3, 4], "missing_branches": [[2, 3]]},
        "n.py": {"missing_lines": [], "missing_branches": []},
    },
    "totals": {"covered_lines": 6, "num_statements": 8, "covered_branches": 1, "num_branches": 2},
}


def test_missing_pool_has_lines_and_branches():
    assert missing_pool(COV) == {("m.py", 3), ("m.py", 4), ("m.py", 2, 3)}


def test_greedy_gain_keeps_only_tests_adding_new_items():
    pool = missing_pool(COV)
    by_test = {
        "test_a": {("m.py", 3), ("m.py", 2, 3), ("m.py", 1)},  # 1 is already covered
        "test_b": {("m.py", 3)},  # nothing new after test_a
        "test_c": {("m.py", 4)},
        "test_d": set(),
    }
    kept, gained = greedy_gain(["test_a", "test_b", "test_c", "test_d"], by_test, pool)
    assert kept == ["test_a", "test_c"]
    assert gained == pool


def test_totals_adds_gained_items():
    assert totals(COV) == (75.0, 50.0)
    assert totals(COV, {("m.py", 3), ("m.py", 2, 3)}) == (87.5, 100.0)
    assert totals({"totals": {}}) == (100.0, 100.0)


def test_covered_by_test_attributes_lines_per_test(tmp_path: Path):
    test = tmp_path / "t.py"
    test.write_text(
        "from calc.ops import safe_div\n\n"
        "def test_zero():\n    assert safe_div(1, 0) is None\n\n"
        "def test_nonzero():\n    assert safe_div(4, 2) == 2\n"
    )
    with Sandbox(FIXTURE, DEFAULT_EXCLUDE) as sb:
        (sb.root / "tests" / "test_new.py").write_text(test.read_text())
        result = sb.run_pytest(["tests/test_new.py"], 60)
        by_test = covered_by_test(sb.data_file, sb.root)
    assert {n: o.status for n, o in result.outcomes.items()} == {"test_zero": "passed", "test_nonzero": "passed"}
    # safe_div: line 20 is `if b == 0`, 21 `return None`, 22 `return a / b`
    assert ("calc/ops.py", 21) in by_test["test_zero"] and ("calc/ops.py", 22) not in by_test["test_zero"]
    assert ("calc/ops.py", 22) in by_test["test_nonzero"]
    assert ("calc/ops.py", 20, 21) in by_test["test_zero"]  # branch arc
    assert all(not item[0].startswith("tests/") for items in by_test.values() for item in items)


def test_baseline_measures_python_subprocesses():
    test = (
        "import subprocess, sys\n\n"
        "def test_cli():\n"
        "    subprocess.run([sys.executable, '-c', 'from calc.stats import mean; mean([2, 4])'], check=True)\n"
    )
    executed = {}
    with Sandbox(FIXTURE, DEFAULT_EXCLUDE) as sb:
        (sb.root / "tests" / "test_sub.py").write_text(test)
        for sub in (False, True):
            sb.run_pytest(["tests/test_sub.py"], 60, subprocesses=sub)
            executed[sub] = sb.coverage_json()["files"].get("calc/stats.py", {}).get("executed_lines", [])
    assert 5 not in executed[False]  # `return safe_div(...)` only ran in the child process
    assert 5 in executed[True]
