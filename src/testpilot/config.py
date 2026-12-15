"""testpilot.toml loading."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

# Paths never treated as source under test (fnmatch on repo-relative posix paths;
# also handed to coverage.py as `omit`).
DEFAULT_EXCLUDE = [
    "tests/*", "*/tests/*", "test/*", "*/test/*",
    "test_*.py", "*/test_*.py", "*_test.py",
    "conftest.py", "*/conftest.py", "setup.py", "noxfile.py",
    "docs/*", ".venv/*", "venv/*", "build/*",
]


@dataclass
class Config:
    provider: str = "gemini"  # gemini | groq | ollama
    model: str = "gemini-2.5-flash"
    max_functions: int = 10
    timeout: int = 60  # seconds per pytest run of one generated test file
    exclude: list[str] = field(default_factory=list)

    @property
    def all_excludes(self) -> list[str]:
        return DEFAULT_EXCLUDE + self.exclude


def load_config(repo: Path) -> Config:
    path = repo / "testpilot.toml"
    if not path.exists():
        return Config()
    data = tomllib.loads(path.read_text()).get("testpilot", {})
    unknown = set(data) - {f.name for f in fields(Config)}
    if unknown:
        raise ValueError(f"unknown keys in {path}: {sorted(unknown)}")
    return Config(**data)
