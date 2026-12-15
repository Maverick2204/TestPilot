import shutil
from pathlib import Path
from typing import Any

import pytest

from testpilot.config import DEFAULT_EXCLUDE
from testpilot.sandbox import Sandbox

FIXTURE = Path(__file__).parent / "fixtures" / "tinyrepo"


@pytest.fixture
def tinyrepo(tmp_path: Path) -> Path:
    """A private copy of the fixture repo (tests may write into it)."""
    dest = tmp_path / "tinyrepo"
    shutil.copytree(FIXTURE, dest)
    return dest


@pytest.fixture(scope="session")
def baseline_cov() -> dict[str, Any]:
    """Coverage JSON of the fixture's own test suite, measured in a sandbox."""
    with Sandbox(FIXTURE, DEFAULT_EXCLUDE) as sb:
        sb.run_pytest([], 120)
        return sb.coverage_json()
