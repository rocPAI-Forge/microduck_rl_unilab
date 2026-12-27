# Roller sprint v4 (Microduck Arena 2 m Roller Sprint)

Own ROCm entry on the rollers rig:
[`roller-sprint-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M97FG6NVDB0HCDAST41A)
**1.985 s, 5/5** ([`arena_score.txt`](arena_score.txt)). Replaces the earlier Hub
bootstrap ([`../roller_sprint/`](../roller_sprint/), 3.527 s) for board credit.


**Archive:** [`roller-sprint-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/roller-sprint-xl330-unilab-v1) — index [`docs/POLICIES_HUB.md`](../../docs/POLICIES_HUB.md).
`model_15025` resumes [`../sprint_race_v2/`](../sprint_race_v2/) `model_14500` on
`microduck_roller_sprint_v4_flat`. Commands stay on the Arena roller band
(0.30–2.00 m/s), so `deploy/policy.onnx` is a plain export (no remap).

What made it work is the roller home keyframe in
`assets/robots/microduck/rollers/locomotion_task_rollers.xml`. v1–v3 loaded the
legs keyframe, which leaves out the four passive wheel joints, so every episode
started from all-zero joints and fell within a few steps.

```bash
uv run --no-sync microduck-train --algo ppo --task microduck_roller_sprint_v4_flat --sim mujoco \
  algo.load_run="$(pwd)/examples/sprint_race_v2" algo.checkpoint=14500 \
  algo.num_envs=2048 training.no_play=true
uv run arena score examples/roller_v4/deploy/policy.onnx --event roller-sprint-2m
```
