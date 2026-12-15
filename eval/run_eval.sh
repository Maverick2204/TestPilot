#!/usr/bin/env bash
# Reproduce eval/results.md. Needs: eval/repos/<name> clones, eval/venvs/<venv> with
# the repo's deps + `pip install -e ..[ollama]`, and `ollama serve` with the model pulled.
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${MODEL:-qwen2.5-coder:7b}
MAX=${MAX:-8}
unset PYTHONPATH
ALL=("f1:f1-pit-strategy-optimizer" "recsys:two-stage-recsys" "lib:python-tabulate")
for spec in "${@:-${ALL[@]}}"; do  # args: subset of specs, e.g. recsys:two-stage-recsys
  venv=${spec%%:*}; repo=${spec#*:}
  echo "=== $repo"
  rm -rf "repos/$repo/tests/generated" "repos/$repo/test/generated"
  (cd "repos/$repo" && "../../venvs/$venv/bin/testpilot" generate --provider ollama --model "$MODEL" \
      --max "$MAX" --report-dir "../../reports/$repo")
done
python3 summarize.py > results.md
