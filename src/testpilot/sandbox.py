"""Run pytest under coverage in a throwaway copy of the repo."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .discover import list_files

# Loaded into every pytest run via `-p testpilot_nonet`.
NONET_PLUGIN = '''\
import socket

def _blocked(*args, **kwargs):
    raise OSError("network access is disabled in the TestPilot sandbox")

socket.socket.connect = _blocked
socket.socket.connect_ex = _blocked
socket.create_connection = _blocked
socket.getaddrinfo = _blocked
'''

SECRET_MARKERS = ("KEY", "TOKEN", "SECRET", "PASSWORD", "CREDENTIAL")


@dataclass
class Outcome:
    status: str  # passed | failed | skipped
    message: str = ""


@dataclass
class RunResult:
    outcomes: dict[str, Outcome] = field(default_factory=dict)  # test function -> outcome
    output: str = ""
    timed_out: bool = False


def parse_junit(path: Path) -> dict[str, Outcome]:
    """Outcome per test *function*: parametrized cases collapse, any failure fails it."""
    out: dict[str, Outcome] = {}
    if not path.exists():
        return out
    for case in ET.parse(path).iter("testcase"):
        name = case.get("name", "").split("[")[0]
        bad = case.find("failure")
        if bad is None:
            bad = case.find("error")
        if bad is not None:
            text = f"{bad.get('message', '')}\n{bad.text or ''}".strip()
            out[name] = Outcome("failed", text[-1500:])
        elif case.find("skipped") is not None:
            out.setdefault(name, Outcome("skipped"))
        elif name not in out:
            out[name] = Outcome("passed")
    return out


class Sandbox:
    """A copy of the repo; generated tests are only ever written here first."""

    def __init__(self, repo: Path, omit: list[str]):
        self.tmp = Path(tempfile.mkdtemp(prefix="testpilot-"))
        self.root = self.tmp / "repo"
        self.tool = self.tmp / "_tp"
        self.tool.mkdir()
        for rel in list_files(repo):
            dest = self.root / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(repo / rel, dest)
        self.root.mkdir(exist_ok=True)
        (self.tool / "testpilot_nonet.py").write_text(NONET_PLUGIN)
        self.data_file = self.tool / ".coverage"
        self.rcfile = self.tool / "coveragerc"
        self.rcfile.write_text(
            "[run]\nbranch = True\ndynamic_context = test_function\nsource = .\n"
            f"data_file = {self.data_file}\nomit =\n" + "".join(f"    {p}\n" for p in omit)
        )
        self.env = {k: v for k, v in os.environ.items()
                    if not any(m in k.upper() for m in SECRET_MARKERS)}  # LLM-written code never sees API keys
        self.env["PYTHONPATH"] = os.pathsep.join(
            [str(self.tool), str(self.root), str(self.root / "src"), os.environ.get("PYTHONPATH", "")])
        self.env["PYTHONDONTWRITEBYTECODE"] = "1"

    def __enter__(self) -> Sandbox:
        return self

    def __exit__(self, *exc: object) -> None:
        shutil.rmtree(self.tmp, ignore_errors=True)

    def run_pytest(self, args: list[str], timeout: float, subprocesses: bool = False) -> RunResult:
        """`subprocesses=True` also measures Python child processes (suites that shell out to the CLI)."""
        junit = self.tool / "junit.xml"
        junit.unlink(missing_ok=True)
        for f in self.tool.glob(".coverage*"):
            f.unlink()
        rc = self.rcfile
        if subprocesses:
            rc = self.tool / "coveragerc-sub"
            rc.write_text(self.rcfile.read_text().replace("[run]\n", "[run]\npatch = subprocess\n"))
        cmd = [sys.executable, "-m", "coverage", "run", f"--rcfile={rc}", "-m", "pytest",
               *args, "-q", "-p", "testpilot_nonet", "-p", "no:cacheprovider",
               "-o", "addopts=", f"--junitxml={junit}"]
        try:
            proc = subprocess.run(cmd, cwd=self.root, env=self.env, capture_output=True,
                                  text=True, timeout=timeout, start_new_session=True)
        except subprocess.TimeoutExpired:
            return RunResult(output=f"timed out after {timeout}s", timed_out=True)
        if subprocesses:  # child processes write .coverage.<suffix> files: merge them into data_file
            subprocess.run([sys.executable, "-m", "coverage", "combine", f"--rcfile={rc}", "-q"],
                           cwd=self.root, env=self.env, capture_output=True)
        return RunResult(parse_junit(junit), (proc.stdout + proc.stderr)[-4000:])

    def coverage_json(self) -> dict[str, Any]:
        out = self.tool / "coverage.json"
        out.unlink(missing_ok=True)
        subprocess.run([sys.executable, "-m", "coverage", "json", f"--rcfile={self.rcfile}",
                        "-o", str(out), "-q"], cwd=self.root, env=self.env, capture_output=True)
        if not out.exists():  # "No data to report"
            return {"files": {}, "totals": {}}
        data: dict[str, Any] = json.loads(out.read_text())
        return data
