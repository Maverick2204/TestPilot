"""Coverage set arithmetic.

An *item* is something coverage can count: a line `(file, line)` or a branch arc
`(file, from, to)`. The *pool* is every item the baseline suite leaves uncovered;
a generated test only earns its keep by covering items still in the pool.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from coverage import CoverageData

Item = tuple[Any, ...]  # (file, line) | (file, from_line, to_line)


def missing_pool(cov_json: dict[str, Any]) -> set[Item]:
    pool: set[Item] = set()
    for f, d in cov_json.get("files", {}).items():
        pool |= {(f, ln) for ln in d.get("missing_lines", [])}
        pool |= {(f, a, b) for a, b in d.get("missing_branches", [])}
    return pool


def covered_by_test(data_file: Path, root: Path) -> dict[str, set[Item]]:
    """Items covered per test function (key = function name; '' = import time)."""
    data = CoverageData(basename=str(data_file))
    data.read()
    out: dict[str, set[Item]] = {}
    for ctx in data.measured_contexts():
        data.set_query_contexts([f"^{re.escape(ctx)}$"])
        items: set[Item] = set()
        for path in data.measured_files():
            try:
                rel = Path(path).resolve().relative_to(root.resolve()).as_posix()
            except ValueError:
                continue
            items |= {(rel, ln) for ln in data.lines(path) or ()}
            items |= {(rel, a, b) for a, b in data.arcs(path) or ()}
        key = ctx.rsplit(".", 1)[-1] if ctx else ""  # "test_mod.test_foo" -> "test_foo"
        out.setdefault(key, set()).update(items)
    return out


def greedy_gain(passed: list[str], by_test: dict[str, set[Item]],
                pool: set[Item]) -> tuple[list[str], set[Item]]:
    """Keep each test (in order) that covers at least one pool item not yet gained."""
    kept: list[str] = []
    gained: set[Item] = set()
    for name in passed:
        new = (by_test.get(name, set()) & pool) - gained
        if new:
            kept.append(name)
            gained |= new
    return kept, gained


def totals(cov_json: dict[str, Any], gained: set[Item] | None = None) -> tuple[float, float]:
    """(line %, branch %) of a coverage JSON report, plus any extra gained items."""
    gained = gained or set()
    t = cov_json.get("totals", {})
    lines = t.get("covered_lines", 0) + sum(1 for i in gained if len(i) == 2)
    branches = t.get("covered_branches", 0) + sum(1 for i in gained if len(i) == 3)
    n_lines, n_br = t.get("num_statements", 0), t.get("num_branches", 0)
    return (100.0 * lines / n_lines if n_lines else 100.0,
            100.0 * branches / n_br if n_br else 100.0)
