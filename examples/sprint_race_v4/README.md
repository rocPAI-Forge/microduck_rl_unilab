# Sprint race v4 (Microduck Arena 2 m Sprint)

Resume of [`../sprint_race_v2/`](../sprint_race_v2/) after v3 failed the
1.403 s gate (mean_vx stayed ~1.45 m/s). Changes vs v3:

- `tracking_lin_vel` off (no pull toward unreachable cmds)
- progress weights 10, `speed_cap` 3.5
- `stride_cap` 0.10 → **0.18**, thigh swing cap 50° → **75°**
- light `air_time`, weaker `action_rate` / `upright`

Remap Arena 0.20–1.20 onto 2.2–3.0. The race_v2 weights under this remap already
score **1.384 s @ 5/5** and are entered as
[`sprint-race-straight-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M901WQAN76QJ1ATHGQKE)
(`examples/sprint_race_v4/deploy/`).

## Train

```bash
uv run --no-sync microduck-train --algo ppo --task microduck_sprint_race_v4_flat --sim mujoco \
  algo.load_run="$(pwd)/examples/sprint_race_v2" algo.checkpoint=14500 \
  algo.num_envs=2048 training.no_play=true
```
