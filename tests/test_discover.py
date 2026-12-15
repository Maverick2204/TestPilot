from pathlib import Path

import git

from testpilot.config import DEFAULT_EXCLUDE
from testpilot.discover import changed_lines, discover, module_path, parse_diff, select_targets

from .conftest import FIXTURE

DIFF = """\
diff --git a/pkg/a.py b/pkg/a.py
--- a/pkg/a.py
+++ b/pkg/a.py
@@ -3,0 +4,2 @@ def f():
+    x = 1
+    y = 2
@@ -10 +12 @@ def g():
-    return 1
+    return 2
@@ -20,3 +22,0 @@ def h():
diff --git a/old.py b/old.py
--- a/old.py
+++ /dev/null
"""


def test_parse_diff_collects_new_side_lines():
    assert parse_diff(DIFF) == {"pkg/a.py": {4, 5, 12, 22}}


def test_module_path_handles_src_layout_and_packages(tmp_path: Path):
    assert module_path("src/pkg/mod.py", tmp_path) == "pkg.mod"
    assert module_path("pkg/__init__.py", tmp_path) == "pkg"
    assert module_path("top.py", tmp_path) == "top"
    (tmp_path / "src").mkdir()
    (tmp_path / "src" / "__init__.py").touch()  # `src` used as a package: `from src.mod import f`
    assert module_path("src/mod.py", tmp_path) == "src.mod"


def test_discover_maps_coverage_to_functions(baseline_cov):
    fns = {f.qualname: f for f in discover(FIXTURE, DEFAULT_EXCLUDE, baseline_cov)}
    assert {"add", "clamp", "safe_div", "Stack.__init__", "Stack.push", "Stack.pop", "mean"} <= set(fns)
    assert fns["add"].missing == 0 and fns["add"].coverage_pct == 100
    assert fns["safe_div"].missing_lines == [20, 21, 22]  # only the def line ran (at import)
    assert fns["clamp"].missing_lines  # raise / lo / hi paths uncovered
    assert all(not f.file.startswith("tests/") for f in fns.values())


def test_select_targets_orders_changed_then_most_missing(baseline_cov):
    fns = discover(FIXTURE, DEFAULT_EXCLUDE, baseline_cov, changed={"calc/stats.py": {5}})
    targets = select_targets(fns, max_n=10)
    assert targets[0].qualname == "mean"  # changed beats everything
    assert "add" not in [t.qualname for t in targets]  # fully covered: nothing to gain
    missing = [t.missing for t in targets[1:]]
    assert missing == sorted(missing, reverse=True)
    assert [t.qualname for t in select_targets(fns, changed_only=True)] == ["mean"]
    assert [t.qualname for t in select_targets(fns, target="pop")] == ["Stack.pop"]
    assert [t.qualname for t in select_targets(fns, target="calc/ops.py::clamp")] == ["clamp"]
    assert {t.file for t in select_targets(fns, target="calc/stats.py")} == {"calc/stats.py"}


def test_changed_lines_against_merge_base(tmp_path: Path):
    repo = git.Repo.init(tmp_path, initial_branch="main")
    actor = git.Actor("t", "t@example.com")
    (tmp_path / "m.py").write_text("def f():\n    return 1\n")
    repo.index.add(["m.py"])
    repo.index.commit("init", author=actor, committer=actor)
    repo.git.checkout("-b", "feature")
    (tmp_path / "m.py").write_text("def f():\n    return 2\n\n\ndef g():\n    return 3\n")
    assert changed_lines(tmp_path, "main") == {"m.py": {2, 3, 4, 5, 6}}
