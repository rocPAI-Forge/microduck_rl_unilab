# Hill Climb v2 (Microduck Arena 1.5 m Hill Climb)

`model_14250`: the first checkpoint of [`../hill_race/`](../hill_race/) `model_14249`
resumed on `microduck_hill_race_v2_flat` (one iteration in). Remapped Arena 0.15-1.0
onto 1.6-2.4. Entry
[`hill-race-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M96CSDEJNDXDFKNR15G6):
**1.381 s, 5/5** (was 1.394 s with the same remap on `model_14249`,
[`../hill_race_v2/`](../hill_race_v2/)).


**Archive:** [`hill-race-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/hill-race-xl330-unilab-v1) — index [`docs/POLICIES_HUB.md`](../../docs/POLICIES_HUB.md).
This is a near-identical policy that happened to score better, not a training gain: later
checkpoints of the same run scored 1.56-1.83 s or lost seeds. Arena times move this much
between neighbouring weights.

```bash
uv run arena score examples/hill_v2/deploy/policy.onnx --event hill-climb-1m5
```
