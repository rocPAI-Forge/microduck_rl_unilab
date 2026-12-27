# Hill race (Microduck Arena 1.5 m Hill Climb)

`model_14249`: [`../sprint_race_straight/`](../sprint_race_straight/) resumed
for 2000 iterations on `microduck_hill_race_flat` (8° gravity-tilt scene
matching Arena `hill-climb-1m5`). Arena entry
[`hill-race-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M8VM96BK4QDA1E5K976A):
**1.409 s, 5/5 finishes** ([`arena_score.txt`](arena_score.txt)).


**Archive:** [`hill-race-xl330-unilab-v2`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/hill-race-xl330-unilab-v2) (same bytes as `deploy/policy.onnx`) — index [`docs/POLICIES_HUB.md`](../../docs/POLICIES_HUB.md). The later [`hill-race-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/hill-race-xl330-unilab-v1) is [`hill_v2`](../hill_v2/).
Commands stay at 1.2–1.8 m/s in training; `deploy/policy.onnx` remaps the
Arena sweep 0.15–1.0 onto that band (`scripts/remap_onnx_command.py`).

## Train / score

```bash
uv run --no-sync microduck-train --algo ppo --task microduck_hill_race_flat --sim mujoco \
  algo.load_run="$(pwd)/examples/sprint_race_straight" algo.checkpoint=12250 \
  algo.num_envs=2048 training.no_play=true

uv run --no-sync scripts/export_policy.py <run>/model_14249.pt \
  --owner microduck_hill_race_flat/mujoco --output-dir /tmp/hill
uv run --no-sync scripts/remap_onnx_command.py /tmp/hill/policy.onnx \
  --from 0.15 1.0 --to 1.2 1.8 --output examples/hill_race/deploy/policy.onnx
# in a Microduck Arena checkout:
uv run arena score .../examples/hill_race/deploy/policy.onnx --event hill-climb-1m5
```
