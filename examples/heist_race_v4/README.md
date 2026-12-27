# Sock Heist v4 (Microduck Arena 6 m Sock Heist)

`model_17499`: [`../sprint_race_v2/`](../sprint_race_v2/) `model_14500` resumed for 3000
iterations on `microduck_heist_race_v4_flat`. Entry
[`heist-stopgo-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M95T9D3642VEKP15VYJX):
**9.670 s, 5/5** (was 13.231 s), best at the Arena's 1.05 m/s command
([`arena_score.txt`](arena_score.txt)). `deploy/policy.onnx` is the plain export, no remap.


**Archive:** not in the collection. The weights are `deploy/policy.onnx` here, also at [`heist-stopgo-rocm@e393a025`](https://huggingface.co/alexhegit/microduck-heist-stopgo-rocm/tree/e393a025). Current policy of this line: [`heist-stopgo-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/heist-stopgo-xl330-unilab-v1) — index [`docs/POLICIES_HUB.md`](../../docs/POLICIES_HUB.md).
What made it work is the base environment, not the rewards. v1-v3 resumed the race gait
inside the heist chain (descended from `sprint_stand`), where it fell within 0.3 s before
any learning and every run settled on standing still. v4 keeps race_v2's own task and adds
stop/go commands (1.4-3.0 s, 35% stands), `command_progress` (0 on a zero command) instead
of the ungated progress terms, stillness on red, and yaw/heading tracking cut to
tie-breakers so that standing no longer collects them in full.

The score is a sharp peak: 17250 scored 15.3 s (4/5), and continuing from 17499 (v4b, v4c
with a faster band, v4d) lost seeds within the first checkpoint.

```bash
uv run --no-sync microduck-train --algo ppo --task microduck_heist_race_v4_flat --sim mujoco \
  algo.load_run="$(pwd)/examples/sprint_race_v2" algo.checkpoint=14500 \
  algo.num_envs=2048 training.no_play=true
uv run arena score examples/heist_race_v4/deploy/policy.onnx --event sock-heist-6m
```
