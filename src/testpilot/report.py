"""Run results and their Markdown rendering (console + PR comment)."""

from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TargetResult:
    function: str
    generated: int = 0  # test functions the LLM wrote
    accepted: int = 0  # passed 3/3 runs and raised coverage
    flaky: int = 0  # passed some runs, failed others
    failed: int = 0  # still failing after the feedback round
    redundant: int = 0  # passed but added no coverage
    fixed: bool = False  # the feedback round improved the result
    lines_gained: int = 0
    branches_gained: int = 0
    tokens_in: int = 0
    tokens_out: int = 0
    llm_seconds: float = 0.0
    test_file: str | None = None
    error: str | None = None


@dataclass
class Report:
    model: str
    line_before: float
    branch_before: float
    line_after: float
    branch_after: float
    seconds: float = 0.0
    targets: list[TargetResult] = field(default_factory=list)

    def total(self, attr: str) -> float:
        return sum(getattr(t, attr) for t in self.targets)

    def to_markdown(self) -> str:
        gen, acc = int(self.total("generated")), int(self.total("accepted"))
        tok = int(self.total("tokens_in") + self.total("tokens_out"))
        rate = f"{100 * acc / gen:.0f}%" if gen else "n/a"
        per_test = f"{tok // acc:,} tokens / {self.total('llm_seconds') / acc:.1f}s" if acc else "n/a"
        out = [
            "## TestPilot report",
            "",
            f"**Coverage:** line {self.line_before:.1f}% → {self.line_after:.1f}% "
            f"(**{self.line_after - self.line_before:+.1f}**) · branch {self.branch_before:.1f}% → "
            f"{self.branch_after:.1f}% (**{self.branch_after - self.branch_before:+.1f}**)",
            "",
            f"**Tests:** {acc} accepted / {gen} generated ({rate}) · "
            f"{int(self.total('flaky'))} flaky rejected · {int(self.total('failed'))} failing discarded · "
            f"{int(self.total('redundant'))} redundant · feedback fixed {int(self.total('fixed'))} target(s)",
            "",
            f"**Cost:** {int(self.total('tokens_in')):,} tokens in / {int(self.total('tokens_out')):,} out · "
            f"LLM {self.total('llm_seconds'):.0f}s · wall {self.seconds:.0f}s · "
            f"per accepted test: {per_test} · model `{self.model}`",
        ]
        if self.targets:
            out += ["", "| Function | Gen | Acc | Flaky | Failed | +Lines | +Branches | Tokens | LLM s | File |",
                    "|---|---|---|---|---|---|---|---|---|---|"]
            for t in self.targets:
                file = f"`{t.test_file}`" if t.test_file else (f"error: {t.error[:60]}" if t.error else "—")
                out.append(
                    f"| `{t.function}` | {t.generated} | {t.accepted} | {t.flaky} | {t.failed} | "
                    f"{t.lines_gained} | {t.branches_gained} | {t.tokens_in + t.tokens_out:,} | "
                    f"{t.llm_seconds:.0f} | {file} |")
        else:
            out += ["", "_No functions with missing coverage matched._"]
        return "\n".join(out) + "\n"
