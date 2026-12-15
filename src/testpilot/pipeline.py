"""Generate -> run in sandbox -> accept/fix -> write. The acceptance filter lives here."""

from __future__ import annotations

import ast
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .config import Config
from .context import Context, build_context
from .coverage_diff import Item, covered_by_test, greedy_gain, missing_pool, totals
from .discover import Function, changed_lines, discover, list_files, module_path, select_targets
from .llm import Generator, LLMResult
from .report import Report, TargetResult
from .sandbox import Outcome, Sandbox

RUNS = 3  # a test must pass this many runs in a row
GENERATED_DIR = "tests/generated"


@dataclass
class Evaluation:
    passed: list[str]
    failed: dict[str, str]  # name -> error message
    flaky: list[str]
    by_test: dict[str, set[Item]]
    tests: list[str]  # top-level test functions in the code, whether or not they ran

    @property
    def failed_tests(self) -> int:
        return len(set(self.tests) - set(self.passed) - set(self.flaky))

    @property
    def broken(self) -> str:
        """Why the module itself failed (syntax/collection error), if it did."""
        return next((m for n, m in self.failed.items() if n not in self.tests), "")


def classify(runs: list[dict[str, Outcome]]) -> tuple[list[str], dict[str, str], list[str]]:
    """Split tests into (passed every run, failed every run, flaky). Skipped tests are dropped."""
    names = list(dict.fromkeys(n for r in runs for n in r))
    passed: list[str] = []
    failed: dict[str, str] = {}
    flaky: list[str] = []
    for n in names:
        outs = [r.get(n, Outcome("failed", "not run")) for r in runs]
        statuses = {o.status for o in outs}
        if statuses == {"passed"}:
            passed.append(n)
        elif "passed" in statuses:
            flaky.append(n)
        elif "failed" in statuses:
            failed[n] = next(o.message for o in outs if o.status == "failed")
    return passed, failed, flaky


def prune(code: str, keep: set[str]) -> str:
    """Drop every top-level test function/class not in `keep`; helpers and imports stay."""
    tree = ast.parse(code)
    tree.body = [n for n in tree.body if not (
        (isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")
         and n.name not in keep)
        or (isinstance(n, ast.ClassDef) and n.name.startswith("Test")))]
    return ast.unparse(tree) + "\n"


def evaluate(sb: Sandbox, rel: str, code: str, timeout: float) -> Evaluation:
    """Write `code` into the sandbox and run it up to RUNS times; coverage from run 1."""
    path = sb.root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(code)
    try:
        tree = ast.parse(code)
    except SyntaxError as e:
        return Evaluation([], {"<syntax>": f"SyntaxError: {e}"}, [], {}, [])
    top_level = [n.name for n in tree.body
                 if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name.startswith("test")]
    runs = []
    by_test: dict[str, set[Item]] = {}
    for i in range(RUNS):
        r = sb.run_pytest([rel], timeout)
        runs.append(r)
        if i == 0:
            by_test = covered_by_test(sb.data_file, sb.root) if sb.data_file.exists() else {}
            if not any(o.status == "passed" for o in r.outcomes.values()):
                break  # nothing can be accepted; skip the reruns
    passed, failed, flaky = classify([r.outcomes for r in runs])
    passed = [n for n in passed if n in top_level]  # test-class methods would be pruned away later
    if not runs[0].outcomes:
        failed["<collection>"] = runs[0].output
    return Evaluation(passed, failed, flaky, by_test, top_level)


def run_target(fn: Function, ctx: Context, gen: Generator, sb: Sandbox, pool: set[Item],
               rel: str, timeout: float) -> tuple[TargetResult, str | None, set[Item]]:
    """Generate tests for one function; return (result, accepted code or None, items gained)."""
    res = TargetResult(fn.id)

    def account(out: LLMResult) -> LLMResult:
        res.tokens_in += out.tokens_in
        res.tokens_out += out.tokens_out
        res.llm_seconds += out.seconds
        return out

    out = account(gen.generate(ctx))
    code, invalid = out.code, out.invalid
    ev = evaluate(sb, rel, code, timeout)
    res.generated = len(ev.tests) + invalid
    flaky = set(ev.flaky)
    if ev.failed or invalid:  # one feedback round
        failures = ev.failed | ({"<invalid>": f"{invalid} test(s) were not valid Python"} if invalid else {})
        fixed = account(gen.fix(ctx, code, failures))
        ev2 = evaluate(sb, rel, fixed.code, timeout)
        flaky |= set(ev2.flaky)
        res.generated = max(res.generated, len(ev2.tests) + fixed.invalid)
        if len(ev2.passed) > len(ev.passed):
            code, ev, invalid, res.fixed = fixed.code, ev2, fixed.invalid, True
    res.flaky, res.failed = len(flaky), ev.failed_tests + invalid
    if not ev.passed and (ev.broken or not ev.tests):  # say why nothing ran instead of a silent 0/0
        res.error = " ".join((ev.broken or "LLM returned no tests").split())[-200:]

    kept, gained = greedy_gain(ev.passed, ev.by_test, pool)
    if kept and set(kept) != set(ev.tests):  # something must go: prune, then re-verify
        code = prune(code, set(kept))
        survivors = evaluate(sb, rel, code, timeout).passed  # pruning must not break the rest
        if set(kept) - set(survivors):
            kept, gained = greedy_gain([n for n in kept if n in survivors], ev.by_test, pool)
            code = prune(code, set(kept))
    res.redundant = len(ev.passed) - len(kept)
    if not kept:
        (sb.root / rel).unlink(missing_ok=True)
        return res, None, set()

    code = f"# Generated by TestPilot for {fn.id}: passed {RUNS}/{RUNS} runs and raised coverage.\n" + code
    (sb.root / rel).write_text(code)
    gained |= ev.by_test.get("", set()) & pool  # import-time lines this file newly reaches
    res.accepted = len(kept)
    res.lines_gained = sum(1 for i in gained if len(i) == 2)
    res.branches_gained = len(gained) - res.lines_gained
    res.test_file = rel
    return res, code, gained


def output_path(repo: Path, sb: Sandbox, fn: Function) -> str:
    slug = (module_path(fn.file, repo) + "_" + fn.qualname).replace(".", "_")
    rel, n = f"{GENERATED_DIR}/test_{slug}.py", 2
    while (repo / rel).exists() or (sb.root / rel).exists():
        rel, n = f"{GENERATED_DIR}/test_{slug}_{n}.py", n + 1
    return rel


def write_test(repo: Path, rel: str, code: str) -> None:
    dest = (repo / rel).resolve()
    if not dest.is_relative_to((repo / GENERATED_DIR).resolve()):  # never touch anything else
        raise RuntimeError(f"refusing to write outside {GENERATED_DIR}: {rel}")
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(code)


def baseline(sb: Sandbox, cfg: Config) -> dict[str, Any]:
    sb.run_pytest([], cfg.timeout * 10, subprocesses=True)  # whole suite: 10x the per-file budget
    return sb.coverage_json()


def scan(repo: Path, cfg: Config, base: str | None = None) -> tuple[list[Function], dict[str, Any]]:
    with Sandbox(repo, cfg.all_excludes) as sb:
        cov = baseline(sb, cfg)
    return discover(repo, cfg.all_excludes, cov, changed_lines(repo, base) if base else None), cov


def run(repo: Path, cfg: Config, make_gen: Callable[[], Generator], *,
        target: str | None = None, max_n: int = 10, base: str | None = None,
        log: Callable[[str], None] = lambda _: None) -> Report:
    t0 = time.perf_counter()
    with Sandbox(repo, cfg.all_excludes) as sb:
        log("Measuring baseline coverage...")
        cov = baseline(sb, cfg)
        changed = changed_lines(repo, base) if base else None
        fns = discover(repo, cfg.all_excludes, cov, changed)
        targets = select_targets(fns, target, max_n, changed_only=base is not None)
        pool, all_gained = missing_pool(cov), set()
        files = [f for f in list_files(repo) if f.endswith(".py")]
        report = Report(cfg.model, *totals(cov), *totals(cov))
        gen = make_gen() if targets else None  # only build the LLM client when there is work
        for i, fn in enumerate(targets, 1):
            log(f"[{i}/{len(targets)}] {fn.id} ({fn.coverage_pct:.0f}% covered)")
            rel = output_path(repo, sb, fn)
            try:
                ctx = build_context(repo, fn, files, cfg.all_excludes)
                assert gen is not None
                res, code, gained = run_target(fn, ctx, gen, sb, pool, rel, cfg.timeout)
            except Exception as e:  # one bad target (API error, odd source) must not sink the run
                res, code, gained = TargetResult(fn.id, error=f"{type(e).__name__}: {e}"), None, set()
                (sb.root / rel).unlink(missing_ok=True)
            if code:
                write_test(repo, rel, code)
            pool -= gained
            all_gained |= gained
            report.targets.append(res)
            log(f"    accepted {res.accepted}/{res.generated}, +{res.lines_gained} lines, "
                f"+{res.branches_gained} branches" + (f" ({res.error})" if res.error else ""))
        report.line_after, report.branch_after = totals(cov, all_gained)
    report.seconds = time.perf_counter() - t0
    return report
