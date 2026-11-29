#!/bin/sh
# Reproduce the README numbers:  scripts/bench.sh models/synth-1g "60 130 300"
# Every constrained run bypasses the OS page cache so swaps are real disk reads.
set -e
cd "$(dirname "$0")/.."
PY=.venv/bin/python
M=${1:-models/synth-1g}
BUDGETS=${2:-"60 130 300"}
N=${3:-16}

echo "##### unconstrained"
$PY -m lsh bench --model "$M" --max-new-tokens "$N"
for B in $BUDGETS; do
  echo "##### budget $B MB (vs unconstrained)"
  $PY -m lsh compare --model "$M" --budget-mb "$B" --max-new-tokens "$N" --no-page-cache | sed -n '/== constrained/,$p'
done
set -- $BUDGETS
MID=${2:-$1}
echo "##### budget $MID MB, prefetch off"
$PY -m lsh bench --model "$M" --budget-mb "$MID" --max-new-tokens "$N" --no-page-cache --no-prefetch
echo "##### budget $MID MB, batch of 4 prompts"
$PY -m lsh compare --model "$M" --budget-mb "$MID" --max-new-tokens "$N" --no-page-cache --batch 4 | sed -n '/== constrained/,$p'
