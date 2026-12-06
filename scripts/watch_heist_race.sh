#!/usr/bin/env bash
# Score heist_race checkpoints on sock-heist-6m as they appear: raw, and remapped
# 0.2-1.2 -> 1.2-2.4 with a zero command kept at zero (switch on |cmd| < 0.01).
set -u
REPO=/home/amd/Repo/microduck_rl_unilab
ARENA=/home/amd/Repo/microduck-arena
RUN=$1
OWNER=${OWNER:-microduck_heist_race_flat}
UNIT=${UNIT:-arena-heist-race}
TAG=${TAG:-heist_race}
OUT=$REPO/examples/$TAG/scores
mkdir -p "$OUT" "$REPO/examples/$TAG/deploy"
LOG=$OUT/watcher.log
GATE=${GATE:-13.231}

score_one() {
  local pt=$1 iter tmp
  iter=$(basename "$pt" .pt); iter=${iter#model_}
  [[ -f $OUT/score_${iter}_remap.txt ]] && return 0
  tmp=$OUT/_tmp_$iter; rm -rf "$tmp"; mkdir -p "$tmp"
  echo "[watch] $iter $(date -Is)" >>"$LOG"
  (cd "$REPO" && uv run --no-sync scripts/export_policy.py "$pt" --owner $OWNER/mujoco --output-dir "$tmp" && \
   uv run --no-sync scripts/remap_onnx_command.py "$tmp/policy.onnx" --from 0.2 1.2 --to 1.2 2.4 --output "$tmp/remap.onnx" && \
   uv run --no-sync scripts/compose_onnx_switch.py --move "$tmp/remap.onnx" --stand "$tmp/policy.onnx" --output "$tmp/remap0.onnx") >>"$LOG" 2>&1 || return 0
  for kind in raw remap; do
    local f=$tmp/policy.onnx; [[ $kind == remap ]] && f=$tmp/remap0.onnx
    (cd "$ARENA" && uv run arena score "$f" --event sock-heist-6m) >"$OUT/score_${iter}_${kind}.txt" 2>>"$LOG"
    if grep -q '5/5 finished' "$OUT/score_${iter}_${kind}.txt"; then
      local s; s=$(sed -n 's/^score \([0-9.]*\)s.*/\1/p' "$OUT/score_${iter}_${kind}.txt" | head -1)
      if python3 -c "import sys; sys.exit(0 if float('$s') < $GATE else 1)"; then
        GATE=$s
        cp "$f" "$REPO/examples/$TAG/deploy/policy.onnx"
        echo "[watch] new best ${s}s iter $iter $kind" >>"$LOG"
      fi
    fi
  done
  rm -rf "$tmp"
}

while true; do
  shopt -s nullglob
  for pt in "$RUN"/model_*.pt; do score_one "$pt"; done
  if ! systemctl --user is-active --quiet $UNIT; then
    for pt in "$RUN"/model_*.pt; do score_one "$pt"; done
    echo "[watch] done $(date -Is)" >>"$LOG"; break
  fi
  sleep 90
done
