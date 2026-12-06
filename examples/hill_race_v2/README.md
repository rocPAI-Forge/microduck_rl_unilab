# Hill Climb remap (Microduck Arena 1.5 m Hill Climb)

[`../hill_race/`](../hill_race/) `model_14249` exported again with the Arena's 0.15-1.0
remapped onto 1.6-2.4 instead of 1.2-1.8: **1.394 s, 5/5** (was 1.409 s). Superseded by
[`../hill_v2/`](../hill_v2/) (1.381 s).

```bash
uv run arena score examples/hill_race_v2/deploy/policy.onnx --event hill-climb-1m5
```
