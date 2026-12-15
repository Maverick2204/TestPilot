"""`testpilot` command line."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import typer
from rich.console import Console
from rich.markdown import Markdown
from rich.table import Table

from . import pipeline
from .config import Config, load_config
from .coverage_diff import totals
from .discover import select_targets
from .llm import LangChainGenerator
from .report import Report

app = typer.Typer(no_args_is_help=True, add_completion=False,
                  help="LLM-powered pytest generator that only keeps tests that pass and raise coverage.")
err = Console(stderr=True)

RepoArg = typer.Option(Path("."), "--repo", "-r", help="Repository root.", exists=True, file_okay=False)
MaxOpt = typer.Option(None, "--max", help="Max functions to target (default: max_functions in testpilot.toml).")
ReportOpt = typer.Option(Path(".testpilot"), help="Where report.md / report.json are written.")


def _config(repo: Path, provider: str | None, model: str | None) -> Config:
    cfg = load_config(repo)
    cfg.provider = provider or cfg.provider
    cfg.model = model or cfg.model
    return cfg


def _finish(report: Report, report_dir: Path) -> None:
    report_dir.mkdir(parents=True, exist_ok=True)
    md = report.to_markdown()
    (report_dir / "report.md").write_text(md)
    (report_dir / "report.json").write_text(json.dumps(asdict(report), indent=2))
    Console().print(Markdown(md))
    err.print(f"Report written to {report_dir}/report.md")


@app.command()
def scan(repo: Path = RepoArg,
         base: str = typer.Option(None, help="Mark functions changed since this git ref."),
         target: str = typer.Option(None, help="File, directory, function name or file::Class.method."),
         limit: int = typer.Option(25, help="Rows to show.")) -> None:
    """Measure coverage and list the functions TestPilot would target, in priority order."""
    cfg = load_config(repo)
    err.print("Running the existing test suite under coverage...")
    fns, cov = pipeline.scan(repo, cfg, base)
    line, branch = totals(cov)
    targets = select_targets(fns, target, limit, changed_only=False)
    table = Table(title=f"{len(fns)} functions, {sum(1 for f in fns if f.missing)} with missing coverage")
    table.add_column("Function", overflow="fold")
    for col in ("Changed", "Coverage", "Missing lines", "Missing branches"):
        table.add_column(col)
    for f in targets:
        table.add_row(f.id, "yes" if f.changed else "", f"{f.coverage_pct:.0f}%",
                      str(len(f.missing_lines)), str(len(f.missing_branches)))
    Console().print(table)
    Console().print(f"Baseline coverage: line {line:.1f}%, branch {branch:.1f}%")


@app.command()
def generate(repo: Path = RepoArg,
             target: str = typer.Option(None, help="File, directory, function name or file::Class.method."),
             max_functions: int = MaxOpt,
             provider: str = typer.Option(None, help="gemini | groq | ollama"),
             model: str = typer.Option(None),
             report_dir: Path = ReportOpt) -> None:
    """Generate tests for the least-covered functions; keep only passing, coverage-raising ones."""
    cfg = _config(repo, provider, model)
    report = pipeline.run(repo, cfg, lambda: LangChainGenerator(cfg.provider, cfg.model),
                          target=target, max_n=max_functions or cfg.max_functions, log=err.print)
    _finish(report, report_dir)


@app.command()
def pr(repo: Path = RepoArg,
       base: str = typer.Option("main", help="Base branch/ref of the pull request."),
       max_functions: int = MaxOpt,
       provider: str = typer.Option(None, help="gemini | groq | ollama"),
       model: str = typer.Option(None),
       report_dir: Path = ReportOpt) -> None:
    """Generate tests only for functions changed since the merge-base with --base."""
    cfg = _config(repo, provider, model)
    report = pipeline.run(repo, cfg, lambda: LangChainGenerator(cfg.provider, cfg.model),
                          max_n=max_functions or cfg.max_functions, base=base, log=err.print)
    _finish(report, report_dir)
