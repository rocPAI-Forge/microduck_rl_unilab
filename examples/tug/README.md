# Tug of War (Microduck Arena)

First entry: the ROCm-trained [`../hill_race/`](../hill_race/) race gait
(`model_14249`, remapped), which rates **+9.4 cm** on `tug-of-war` (two pit
wins on the west seeds). A dedicated backwards `microduck_tug_flat` resume
from `sprint_stand` did not beat this rating in 2000 iterations.

## Score

```bash
uv run arena score examples/tug/deploy/policy.onnx --event tug-of-war
```
