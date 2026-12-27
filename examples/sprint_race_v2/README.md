# Sprint race v2 (Microduck Arena 2 m Sprint)

`model_14500`: [`../sprint_race_straight/`](../sprint_race_straight/) resumed
for 2250 iterations on `microduck_sprint_race_v2_flat` (command band 1.8–2.4
m/s, stronger heading/cross-track). Arena entry updates
`sprint-race-straight-rocm`: **1.403 s, 5/5 finishes**
([`arena_score.txt`](arena_score.txt)), down from 1.411 s.


**Archive:** [`sprint-race-straight-xl330-unilab-v2`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-race-straight-xl330-unilab-v2) (same bytes as `deploy/policy.onnx`) — index [`docs/POLICIES_HUB.md`](../../docs/POLICIES_HUB.md). [`sprint-race-straight-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-race-straight-xl330-unilab-v1) is a later, faster policy.
`deploy/policy.onnx` remaps Arena 0.20–1.20 onto 1.8–2.4.

## Train / score

```bash
uv run --no-sync microduck-train --algo ppo --task microduck_sprint_race_v2_flat --sim mujoco \
  algo.load_run="$(pwd)/examples/sprint_race_straight" algo.checkpoint=12250 \
  algo.num_envs=2048 training.no_play=true

uv run --no-sync scripts/export_policy.py <run>/model_14500.pt \
  --owner microduck_sprint_race_v2_flat/mujoco --output-dir /tmp/sprint_v2
uv run --no-sync scripts/remap_onnx_command.py /tmp/sprint_v2/policy.onnx \
  --from 0.2 1.2 --to 1.8 2.4 --output examples/sprint_race_v2/deploy/policy.onnx
uv run arena score .../examples/sprint_race_v2/deploy/policy.onnx --event sprint-2m
```
