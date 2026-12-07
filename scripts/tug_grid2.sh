#!/usr/bin/env bash
# Finer tug sweep: remap the bout's -0.30 command to v, sanitize (NaN->0, clip 20), rate.
set -u
REPO=/home/amd/Repo/microduck_rl_unilab
ARENA=/home/amd/Repo/microduck-arena
D=$REPO/results/tug_grid2
mkdir -p "$D"
OUT=$D/results.txt

declare -A POL=(
  [race_v2]=$REPO/results/composite/raw/race_v2/policy.onnx
  [hill]=$REPO/results/arena_diag/remap_probe/hill_raw/policy.onnx
)

for name in race_v2 hill; do
  for v in 0.15 0.2 0.25 0.3 0.35 0.4 0.5; do
    f=$D/${name}_v${v}.onnx
    (cd "$REPO" && uv run --no-sync scripts/remap_onnx_command.py "${POL[$name]}" \
       --from -0.3 0.7 --to "$v" "$(python3 -c "print($v+1)")" --output "$f.tmp.onnx" && \
     uv run --no-sync scripts/onnx_sanitize.py "$f.tmp.onnx" --action-clip 20 --obs-clip 1000 --output "$f") >/dev/null 2>&1 || continue
    r=$(cd "$ARENA" && uv run arena score "$f" --event tug-of-war 2>/dev/null | grep -E '^seed|^rating' | tr '\n' ' ')
    echo "$name v=$v :: $r" | tee -a "$OUT"
  done
done
echo DONE | tee -a "$OUT"
