# TestPilot

[![CI](https://github.com/Maverick2204/TestPilot/actions/workflows/ci.yml/badge.svg)](https://github.com/Maverick2204/TestPilot/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**An LLM-powered pytest generator that keeps only tests that pass 3 runs in a row *and* raise coverage.**
It runs as a CLI and as a GitHub Action that comments on pull requests.

Most "AI test generators" paste whatever the model wrote into your repo. TestPilot treats the LLM as an
untrusted proposer. Every generated test runs in a sandbox, and it's kept only if coverage.py shows it
reaches lines or branches your suite didn't reach before.

![demo](docs/demo.gif)
<!-- placeholder: record with `vhs` or `asciinema` running `testpilot scan` then `testpilot generate --max 3` -->

## What it does

1. **Finds targets.** It runs your existing suite under coverage (branch mode), walks the AST for every
   importable function and method, and ranks them. Functions changed since `--base` come first, then the
   ones with the most uncovered lines and branches.
2. **Builds context** for each one: source with uncovered lines marked `# <-- NOT COVERED`, signature,
   docstring, the class constructor for methods, module imports, real call sites, and existing tests that
   mention it.
3. **Generates tests** through LangChain structured output (a Pydantic `GeneratedTests` model) on Gemini,
   Groq or a local Ollama model.
4. **Runs and filters.** Each generated file runs in a throwaway copy of the repo (subprocess, timeout,
   sockets disabled, API keys stripped from the environment). For each test function:
   - it must **pass 3/3 runs**; a mix of passes and failures marks it as flaky, and it's rejected
   - it must **cover at least one line or branch arc** that the baseline suite and the tests already
     accepted don't cover (per-test attribution via coverage.py dynamic contexts)
   - failing tests get **one feedback round**: the errors go back to the LLM for a fix, otherwise they're
     discarded
5. **Writes output** only to `tests/generated/`, plus a before/after coverage and cost report in
   `.testpilot/report.md` and `report.json`. In Action mode the report is posted as a PR comment.

## Quick start

```bash
pip install -e ".[gemini]"        # or [groq], [ollama], [all]
export GOOGLE_API_KEY=...          # or GROQ_API_KEY; Ollama needs only `ollama serve`

cd path/to/your/repo               # its dependencies must be importable from this Python
testpilot scan                     # baseline coverage + ranked targets
testpilot generate --max 10        # least-covered functions
testpilot generate --target src/pkg/mod.py        # a file or directory
testpilot generate --target parse_config          # a function name
testpilot generate --target src/pkg/mod.py::Cls.method
testpilot pr --base main           # only functions changed since merge-base(main, HEAD)
```

Optional `testpilot.toml` in the repo root:

```toml
[testpilot]
provider = "gemini"          # gemini | groq | ollama
model = "gemini-2.5-flash"
max_functions = 10
timeout = 60                 # seconds per pytest run of one generated file (existing suite: 10x)
exclude = ["scripts/*"]      # added to built-in excludes (tests, conftest, venvs, docs, setup.py)
```

## How it works

```mermaid
flowchart LR
    A[Repo / PR] --> B[Sandbox copy<br/>run suite under<br/>coverage --branch]
    B --> C[AST discovery<br/>+ per-function coverage<br/>+ git diff vs base]
    C --> D[Rank targets<br/>changed first,<br/>most uncovered next]
    D --> E[Context builder<br/>source · signature · docstring<br/>callers · imports · existing tests]
    E --> F[LLM via LangChain<br/>structured output]
    F --> G[Run 3x in sandbox<br/>timeout · no network<br/>dynamic contexts]
    G -->|some fail| H[Feed errors back<br/>once]
    H --> G
    G --> I{Per test:<br/>3/3 passes AND<br/>new lines/arcs?}
    I -->|yes| J[tests/generated/]
    I -->|no| K[Discard<br/>flaky · failing · redundant]
    J --> L[Report<br/>coverage Δ · tokens · seconds<br/>PR comment]
```

| Module | Responsibility |
|---|---|
| [`discover.py`](src/testpilot/discover.py) | file listing (git-aware), AST function discovery, per-function coverage, diff parsing, ranking |
| [`sandbox.py`](src/testpilot/sandbox.py) | repo copy, pytest under coverage with dynamic contexts, network block, secret stripping, JUnit parsing |
| [`coverage_diff.py`](src/testpilot/coverage_diff.py) | uncovered pool, per-test coverage, greedy gain, before/after totals |
| [`context.py`](src/testpilot/context.py) | prompt context per function |
| [`llm.py`](src/testpilot/llm.py) | LangChain `init_chat_model` + `with_structured_output`, token/latency accounting |
| [`pipeline.py`](src/testpilot/pipeline.py) | acceptance filter (3-run classification, gain, pruning), feedback loop, safe writer |

**Coverage after** is the union of the baseline coverage and the measured coverage of each accepted
test, computed against coverage.py's own statement and branch totals.

## GitHub Action

```yaml
# .github/workflows/testpilot.yml in the repo you want tests for
on: pull_request
permissions: { contents: read, pull-requests: write }
jobs:
  testpilot:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with: { fetch-depth: 0 }           # merge-base needs history
      - uses: actions/setup-python@v5
        with: { python-version: "3.11" }
      - run: pip install -e . pytest        # your project's dependencies
      - uses: Maverick2204/TestPilot@main
        env: { GOOGLE_API_KEY: "${{ secrets.GOOGLE_API_KEY }}" }
        with: { provider: gemini, max: 5 }
```

The composite action ([`action.yml`](action.yml)) runs `testpilot pr --base origin/<base>`. It posts or
updates one PR comment with the report and the generated files, and uploads `tests/generated/` as the
`testpilot-tests` artifact. It doesn't push to your branch. See
[`examples/testpilot-workflow.yml`](examples/testpilot-workflow.yml).

## Results

_Evaluation in progress: see [eval/results.md](eval/results.md)._

## Limitations

- **External services.** Code that needs a network, database, GPU or real credentials can't be tested
  in the sandbox. Sockets are blocked, so those tests fail and get discarded. This is the main cause of
  rejections on ML and data-pipeline repos.
- **Same interpreter.** Tests run with the Python TestPilot is installed in, so your project's
  dependencies must be installed there. There's no per-run virtualenv.
- **Sandbox, not a jail.** Network blocking is a pytest plugin that patches `socket`, not an OS-level
  namespace. Generated code could still write outside the temp copy. Run it in CI or a container if
  that matters to you.
- **Coverage isn't correctness.** A kept test proves it passes and executes new code. Its assertions
  encode what the code currently *does*, so review generated tests before merging. They're
  characterisation tests, not a spec.
- **Top-level test functions only.** Test classes the LLM writes are dropped.
- **Import-time coverage.** Lines that run when a module is first imported are credited to the file that
  first imports it, not to a specific test.
- **No dollar costs.** The report gives tokens and seconds. Multiply by your provider's price.

## Development

```bash
uv venv && uv pip install -e ".[all,dev]"
pytest -q          # unit tests use a tiny fixture repo in tests/fixtures/tinyrepo and a scripted fake LLM
ruff check . && mypy
```

## License

[MIT](LICENSE)
