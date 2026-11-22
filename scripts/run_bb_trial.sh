#!/usr/bin/env bash
# Third-backbone experiment, stage T (trial): pick the backbone before anything else is run.
# Run from the repo root after
#   source .venv/bin/activate; export PYTHONPATH=src; export OPENROUTER_API_KEY=$(cat ~/.config/prism/openrouter.key)
# For each candidate, in the fixed order below: write its config, then run `full` on the first 25 dev tasks x 2 reps
# (50 runs, a few cents). Selection rule (fixed in advance): the first candidate whose trial gives full success
# >= 45% and invalid_action + infrastructure errors <= 10% of runs. Only `full` is run, so nothing about the method is seen.
set -uo pipefail
CANDIDATES=${CANDIDATES:-"qwen/qwen-2.5-7b-instruct mistralai/mistral-small-3.1-24b-instruct google/gemma-3-12b-it qwen/qwen-2.5-72b-instruct"}
OUT=results/pub/bb_trial
mkdir -p "$OUT"
while pgrep -f "prism_thesis.*run " >/dev/null; do sleep 120; done
for M in $CANDIDATES; do
  echo "== $M $(date -u +%FT%TZ)"
  LINE=$(python scripts/make_backbone_config.py --model "$M" | tee /dev/stderr | tail -1)
  S=$(echo "$LINE" | sed -n 's/.*(slug \(.*\))$/\1/p')
  [ -z "$S" ] && { echo "skip $M"; continue; }
  python -m prism_thesis --config "configs/bb_$S.json" run --split dev --conditions full --limit 25 --reps 2 \
    --workers 8 --out "$OUT/$S.jsonl" --allow-paid --budget-usd 1 || echo "$M trial reported errors"
done
python scripts/bb_trial_summary.py "$OUT"/*.jsonl | tee "$OUT/summary.txt"
