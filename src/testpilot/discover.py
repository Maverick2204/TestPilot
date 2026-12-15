"""Find target functions: AST discovery + coverage per function + git diff."""

from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from fnmatch import fnmatch
from pathlib import Path
from typing import Any

import git

SKIP_DIRS = {".git", ".venv", "venv", "env", "node_modules", "__pycache__", ".tox", ".nox",
             ".mypy_cache", ".pytest_cache", ".ruff_cache", ".testpilot", "site-packages"}


@dataclass
class Function:
    file: str  # repo-relative posix path
    qualname: str  # "func" or "Class.method"
    lineno: int
    end_lineno: int
    statements: int = 0
    missing_lines: list[int] = field(default_factory=list)
    branches: int = 0
    missing_branches: list[tuple[int, int]] = field(default_factory=list)
    changed: bool = False

    @property
    def id(self) -> str:
        return f"{self.file}::{self.qualname}"

    @property
    def name(self) -> str:
        return self.qualname.rsplit(".", 1)[-1]

    @property
    def missing(self) -> int:
        return len(self.missing_lines) + len(self.missing_branches)

    @property
    def coverage_pct(self) -> float:
        total = self.statements + self.branches
        return 100.0 if total == 0 else 100.0 * (total - self.missing) / total


def list_files(repo: Path) -> list[str]:
    """Repo-relative files: git-tracked + untracked-not-ignored, else everything."""
    try:
        files = git.Repo(repo).git.ls_files("-co", "--exclude-standard").splitlines()
    except (git.InvalidGitRepositoryError, git.NoSuchPathError):
        files = [p.relative_to(repo).as_posix() for p in repo.rglob("*")]
    return sorted(f for f in files
                  if not SKIP_DIRS.intersection(Path(f).parts) and (repo / f).is_file())


def is_excluded(rel: str, excludes: list[str]) -> bool:
    return any(fnmatch(rel, pat) for pat in excludes)


def module_path(rel: str, repo: Path) -> str:
    """'src/pkg/mod.py' -> 'pkg.mod' (src layout), unless `src` is itself a package."""
    parts = list(Path(rel).with_suffix("").parts)
    if parts[0] == "src" and not (repo / "src" / "__init__.py").exists():
        parts = parts[1:]
    if parts[-1] == "__init__":
        parts = parts[:-1]
    return ".".join(parts)


def iter_defs(tree: ast.Module) -> list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]]:
    """Importable functions: module-level functions and methods of module-level classes."""
    out: list[tuple[str, ast.FunctionDef | ast.AsyncFunctionDef]] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            out.append((node.name, node))
        elif isinstance(node, ast.ClassDef):
            out += [(f"{node.name}.{m.name}", m) for m in node.body
                    if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
    return out


def discover(repo: Path, excludes: list[str], cov: dict[str, Any],
             changed: dict[str, set[int]] | None = None) -> list[Function]:
    """All importable functions in source files, annotated with coverage and diff info.

    `cov` is a coverage.py JSON report (paths relative to the repo root).
    """
    changed = changed or {}
    files_cov = cov.get("files", {})
    out = []
    for rel in list_files(repo):
        if not rel.endswith(".py") or is_excluded(rel, excludes):
            continue
        try:
            tree = ast.parse((repo / rel).read_text(encoding="utf-8"))
        except (SyntaxError, UnicodeDecodeError):
            continue
        fc = files_cov.get(rel, {})
        executed, missing = set(fc.get("executed_lines", [])), set(fc.get("missing_lines", []))
        if not fc:  # never measured (e.g. no coverage data): count everything as missing
            missing = {n.lineno for n in ast.walk(tree) if isinstance(n, ast.stmt)}
        br_all = [tuple(b) for b in fc.get("executed_branches", []) + fc.get("missing_branches", [])]
        br_missing = [tuple(b) for b in fc.get("missing_branches", [])]
        for qualname, node in iter_defs(tree):
            lo, hi = node.lineno, node.end_lineno or node.lineno
            rng = range(lo, hi + 1)
            fn = Function(
                file=rel, qualname=qualname, lineno=lo, end_lineno=hi,
                statements=sum(1 for ln in executed | missing if ln in rng),
                missing_lines=sorted(ln for ln in missing if ln in rng),
                branches=sum(1 for b in br_all if b[0] in rng),
                missing_branches=sorted((a, b) for a, b in br_missing if a in rng),
                changed=any(ln in rng for ln in changed.get(rel, ())),
            )
            if fn.statements:
                out.append(fn)
    return out


def select_targets(functions: list[Function], target: str | None = None,
                   max_n: int = 10, changed_only: bool = False) -> list[Function]:
    """Functions with something left to cover; changed first, then most missing."""
    fns = [f for f in functions if f.missing and (f.changed or not changed_only)]
    if target:
        t = target.rstrip("/")
        if "::" in t:
            fns = [f for f in fns if f.id == t]
        elif t.endswith(".py") or "/" in t:
            fns = [f for f in fns if f.file == t or f.file.startswith(t + "/")]
        else:
            fns = [f for f in fns if f.qualname == t or f.qualname.endswith("." + t)]
    return sorted(fns, key=lambda f: (not f.changed, -f.missing, f.id))[:max_n]


def parse_diff(diff: str) -> dict[str, set[int]]:
    """Changed (new-side) line numbers per file from a `git diff --unified=0`."""
    out: dict[str, set[int]] = {}
    current: str | None = None
    for line in diff.splitlines():
        if line.startswith("+++ "):
            current = None if line[4:] == "/dev/null" else line[6:]  # strip "b/"
            if current:
                out.setdefault(current, set())
        elif line.startswith("@@") and current:
            m = re.match(r"@@ -\S+ \+(\d+)(?:,(\d+))? @@", line)
            if m:
                start, count = int(m[1]), int(m[2] or 1)
                out[current].update(range(start, start + max(count, 1)))  # pure deletions mark 1 line
    return out


def changed_lines(repo: Path, base: str) -> dict[str, set[int]]:
    """Lines changed in the working tree relative to merge-base(base, HEAD)."""
    g = git.Repo(repo)
    mb = g.merge_base(base, "HEAD")
    ref = mb[0].hexsha if mb else base
    return parse_diff(g.git.diff(ref, "--unified=0", "--no-color", "--", "*.py"))
