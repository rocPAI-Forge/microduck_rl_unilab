# Stop and go v2 (Microduck Arena 6 m Sock Heist)

`model_59750`: [`../heist/`](../heist/) `model_59500` resumed for 250
iterations on `microduck_heist_v2_flat` (Arena-like light timings, 50% stand
draws, stillness weight 6, walk 0.6–1.2 m/s). Later checkpoints of the same
run were worse; this is the best local score.


**Archive:** [`heist-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/heist-xl330-unilab-v1) (same bytes as `deploy/policy.onnx`) — index [`docs/POLICIES_HUB.md`](../../docs/POLICIES_HUB.md).
Arena entry updates `heist-stopgo-rocm`: **13.231 s, 5/5 finishes**
([`arena_score.txt`](arena_score.txt)), down from 13.516 s.

## Train / score

```bash
uv run --no-sync microduck-train --algo ppo --task microduck_heist_v2_flat --sim mujoco \
  algo.load_run="$(pwd)/examples/heist" algo.checkpoint=59500 \
  algo.num_envs=2048 training.no_play=true

uv run --no-sync scripts/export_policy.py <run>/model_59750.pt \
  --owner microduck_heist_v2_flat/mujoco --output-dir examples/heist_v2/deploy
uv run arena score .../examples/heist_v2/deploy/policy.onnx --event sock-heist-6m
```
