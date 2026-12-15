"""Everything the LLM needs to know about one function."""

from __future__ import annotations

import ast
import functools
import re
from dataclasses import dataclass, field
from pathlib import Path

from .discover import Function, is_excluded, iter_defs, module_path

MAX_CALLERS = 5
MAX_TESTS = 3
MAX_TEST_LINES = 40
MAX_SYMBOLS = 12
MAX_SYMBOL_LINES = 15


@functools.cache
def _parse(path: Path) -> tuple[str, ast.Module] | None:
    try:
        text = path.read_text(encoding="utf-8")
        return text, ast.parse(text)
    except (OSError, SyntaxError, UnicodeDecodeError):
        return None


@dataclass
class Context:
    function: Function
    module: str
    import_line: str
    signature: str
    docstring: str | None
    source: str  # with uncovered lines marked
    module_imports: list[str] = field(default_factory=list)
    class_context: str | None = None
    callers: list[str] = field(default_factory=list)
    existing_tests: list[str] = field(default_factory=list)
    symbols: list[str] = field(default_factory=list)

    def render(self) -> str:
        fn = self.function
        parts = [
            f"Function under test: `{fn.qualname}` in `{fn.file}` (module `{self.module}`)",
            f"Import it in the test with:\n{self.import_line}",
            f"Signature: {self.signature}",
            f"Current coverage: {fn.coverage_pct:.0f}% "
            f"({len(fn.missing_lines)} uncovered lines, {len(fn.missing_branches)} uncovered branches)",
        ]
        if self.docstring:
            parts.append(f"Docstring:\n{self.docstring}")
        parts.append("Source (lines marked `# <-- NOT COVERED` / `# <-- BRANCH NOT COVERED` "
                     f"are what the new tests should reach):\n```python\n{self.source}\n```")
        if self.class_context:
            parts.append(f"Enclosing class (constructor):\n```python\n{self.class_context}\n```")
        if self.symbols:
            parts.append("Repo definitions it uses (the only real names: do not invent others):\n```python\n"
                         + "\n\n".join(self.symbols) + "\n```")
        if self.module_imports:
            parts.append("Imports of the module under test:\n```python\n"
                         + "\n".join(self.module_imports) + "\n```")
        if self.callers:
            parts.append("Example call sites:\n" + "\n".join(f"- {c}" for c in self.callers))
        if self.existing_tests:
            parts.append("Existing tests that mention it (match their style, don't duplicate them):\n"
                         + "\n\n".join(f"```python\n{t}\n```" for t in self.existing_tests))
        return "\n\n".join(parts)


def _signature(node: ast.FunctionDef | ast.AsyncFunctionDef) -> str:
    prefix = "async def" if isinstance(node, ast.AsyncFunctionDef) else "def"
    ret = f" -> {ast.unparse(node.returns)}" if node.returns else ""
    return f"{prefix} {node.name}({ast.unparse(node.args)}){ret}"


def _find(tree: ast.Module, qualname: str) -> ast.FunctionDef | ast.AsyncFunctionDef:
    return next(node for q, node in iter_defs(tree) if q == qualname)


def _summary(lines: list[str], node: ast.stmt) -> str:
    """Signature-level view of a top-level definition: enough to call or construct it."""
    if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
        doc = (ast.get_docstring(node) or "").strip().split("\n")[0]
        return _signature(node) + (f"\n    \"\"\"{doc}\"\"\"" if doc else "") + "\n    ..."
    end = node.end_lineno or node.lineno
    if isinstance(node, ast.ClassDef):  # header + class-level fields, then method signatures
        defs = [m for m in node.body if isinstance(m, (ast.FunctionDef, ast.AsyncFunctionDef))]
        first_def = defs[0].lineno if defs else end + 1
        head = lines[node.lineno - 1:min(first_def - 1, node.lineno - 1 + MAX_SYMBOL_LINES)]
        methods = [f"    {_signature(m)}: ..." for m in defs if not m.name.startswith("_") or m.name == "__init__"]
        return "\n".join(head + methods)
    text = "\n".join(lines[node.lineno - 1:end])
    return text if len(text) < 400 else text[:400] + " ..."


def _defined(tree: ast.Module) -> dict[str, ast.stmt]:
    out: dict[str, ast.stmt] = {}
    for n in tree.body:
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
            out[n.name] = n
        elif isinstance(n, (ast.Assign, ast.AnnAssign)):
            targets = n.targets if isinstance(n, ast.Assign) else [n.target]
            out.update({t.id: n for t in targets if isinstance(t, ast.Name)})
    return out


def _referenced(repo: Path, tree: ast.Module, lines: list[str], node: ast.AST) -> list[str]:
    """Summaries of repo-defined names the function uses, from its own module or repo-local imports."""
    used = {n.id for n in ast.walk(node) if isinstance(n, ast.Name)}
    found: dict[str, str] = {}
    local = _defined(tree)
    for name in sorted(used & set(local)):
        if local[name] is not node:
            found[name] = _summary(lines, local[name])
    for imp in tree.body:
        if not (isinstance(imp, ast.ImportFrom) and imp.module and imp.level == 0):
            continue
        base = imp.module.replace(".", "/")
        options = (f"{base}.py", f"{base}/__init__.py", f"src/{base}.py", f"src/{base}/__init__.py")
        path = next((repo / c for c in options if (repo / c).is_file()), None)
        parsed = _parse(path) if path else None
        if parsed is None:
            continue
        defs = _defined(parsed[1])
        for alias in imp.names:
            local_name = alias.asname or alias.name
            if local_name in used and alias.name in defs and local_name not in found:
                found[local_name] = f"# from {imp.module}\n" + _summary(parsed[0].splitlines(), defs[alias.name])
    return list(found.values())[:MAX_SYMBOLS]


def build_context(repo: Path, fn: Function, files: list[str], excludes: list[str]) -> Context:
    """`files` is the repo's .py file list (repo-relative); used for callers and tests."""
    parsed = _parse(repo / fn.file)
    if parsed is None:
        raise ValueError(f"cannot parse {fn.file}")
    text, tree = parsed
    lines = text.splitlines()
    node = _find(tree, fn.qualname)

    start = min([d.lineno for d in node.decorator_list] + [node.lineno])
    branch_lines = {a for a, _ in fn.missing_branches}
    src = []
    for ln in range(start, (node.end_lineno or node.lineno) + 1):
        mark = ("  # <-- NOT COVERED" if ln in fn.missing_lines
                else "  # <-- BRANCH NOT COVERED" if ln in branch_lines else "")
        src.append(lines[ln - 1] + mark)

    module = module_path(fn.file, repo)
    owner = fn.qualname.split(".")[0]
    class_context = None
    if "." in fn.qualname:
        cls = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == owner)
        init = next((m for m in cls.body if isinstance(m, ast.FunctionDef) and m.name == "__init__"), None)
        header = lines[cls.lineno - 1]
        class_context = header if init is None or fn.name == "__init__" else (
            header + "\n" + "\n".join(lines[init.lineno - 1:init.end_lineno]))

    word = re.compile(rf"\b{re.escape(fn.name)}\b")
    callers: list[str] = []
    tests: list[str] = []
    for rel in files:
        p = _parse(repo / rel)
        if p is None or not word.search(p[0]):
            continue
        ftext, ftree = p
        flines = ftext.splitlines()
        if is_excluded(rel, excludes):  # test files: collect tests that mention the function
            for n in ftree.body:
                if (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")
                        and len(tests) < MAX_TESTS):
                    body = "\n".join(flines[n.lineno - 1:n.end_lineno])
                    if word.search(body):
                        tests.append("\n".join(body.splitlines()[:MAX_TEST_LINES]))
            continue
        for call in ast.walk(ftree):
            if len(callers) >= MAX_CALLERS:
                break
            if isinstance(call, ast.Call):
                f = call.func
                name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                if name == fn.name and not (rel == fn.file and node.lineno <= call.lineno <= (node.end_lineno or 0)):
                    callers.append(f"{rel}:{call.lineno}: {flines[call.lineno - 1].strip()}")

    return Context(
        function=fn,
        module=module,
        import_line=f"from {module} import {owner}",
        signature=_signature(node),
        docstring=ast.get_docstring(node),
        source="\n".join(src),
        module_imports=[ast.unparse(n) for n in tree.body if isinstance(n, (ast.Import, ast.ImportFrom))],
        class_context=class_context,
        callers=callers,
        existing_tests=tests,
        symbols=_referenced(repo, tree, lines, node),
    )
