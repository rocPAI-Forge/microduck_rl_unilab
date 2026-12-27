# Dense sprint pick (Microduck Arena 2 m Sprint)

Arena-scored dense checkpoint of `microduck_sprint_race_v4_flat` resumed from
[`../sprint_race_v2/`](../sprint_race_v2/) `model_14500` (save every 25 iters).
Entry
[`sprint-race-straight-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M975RYXDWMFM1K8YXWJ3):
**1.354 s, 5/5** (was 1.384 s), remapped Arena 0.20–1.20 → 2.2–3.0
([`arena_score.txt`](arena_score.txt)). Best weight: `model_14725`.


**Archive:** not in the collection. The weights are `deploy/policy.onnx` here, also at [`sprint-race-straight-rocm@8b9180e2`](https://huggingface.co/alexhegit/microduck-sprint-race-straight-rocm/tree/8b9180e2). Current policy of this line: [`sprint-race-straight-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-race-straight-xl330-unilab-v1) — index [`docs/POLICIES_HUB.md`](../../docs/POLICIES_HUB.md).
UniLab mean_vx barely moved; neighbouring checkpoints differ by tens of ms on
the Arena runner, so the gain is from picking by `arena score`, not from a new
reward design.

```bash
uv run --no-sync microduck-train --algo ppo --task microduck_sprint_race_v4_flat --sim mujoco \
  algo.load_run="$(pwd)/examples/sprint_race_v2" algo.checkpoint=14500 \
  algo.save_interval=25 algo.num_envs=2048 training.no_play=true
# export + remap 0.2 1.2 -> 2.2 3.0, then:
uv run arena score examples/dense_sprint/deploy/policy.onnx --event sprint-2m
```
