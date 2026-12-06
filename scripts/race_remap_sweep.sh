#!/usr/bin/env bash
# CPU sweep of command remaps for the sprint (race_v2) and hill (hill_race) exports.
set -u
REPO=/home/amd/Repo/microduck_rl_unilab
ARENA=/home/amd/Repo/microduck-arena
D=$REPO/results/race_remap_sweep
mkdir -p "$D"
OUT=$D/results.txt
SPRINT=$REPO/results/composite/raw/race_v2/policy.onnx
HILL=$REPO/results/arena_diag/remap_probe/hill_raw/policy.onnx

try() { # event src from_lo from_hi lo hi tag
  local f=$D/$7.onnx
  (cd "$REPO" && uv run --no-sync scripts/remap_onnx_command.py "$2" --from "$3" "$4" --to "$5" "$6" --output "$f") >/dev/null 2>&1 || return
  echo "$7 :: $(cd "$ARENA" && uv run arena score "$f" --event "$1" 2>/dev/null | grep '^score ')" | tee -a "$OUT"
}

for lo in 2.0 2.1 2.2 2.3 2.4 2.6; do
  for w in 0.4 0.8 1.2; do
    hi=$(python3 -c "print(round($lo+$w,2))")
    try sprint-2m "$SPRINT" 0.2 1.2 "$lo" "$hi" "sprint_${lo}_${hi}"
  done
done
for lo in 1.4 1.5 1.6 1.7 1.8 2.0; do
  for w in 0.6 0.8 1.0; do
    hi=$(python3 -c "print(round($lo+$w,2))")
    try hill-climb-1m5 "$HILL" 0.15 1.0 "$lo" "$hi" "hill_${lo}_${hi}"
  done
done
echo DONE | tee -a "$OUT"
