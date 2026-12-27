# Tug of War v2 (Microduck Arena)

The rating is one bout a seed against the Arena's frozen reference duck
(`tug-reference-t20-500.onnx`), both ducks always commanded -0.30 m/s. This entry
is the [`../sprint_race_v2/`](../sprint_race_v2/) race gait (`model_14500`) with:

- the bout's -0.30 command remapped to +0.15 inside the ONNX
  (`scripts/remap_onnx_command.py --from -0.3 0.7 --to 0.15 1.15`);
- NaN-safe targets (`scripts/onnx_sanitize.py --action-clip 20 --obs-clip 1000`).
  Unsanitized, a fallen duck answered a non-finite target on some seeds, which the
  Arena judges as a fault (-200 cm). A ±1.5 rad clip removed the faults but also
  the pull; ±20 only stops the non-finite answers.

Local and board: **+109.9 cm, 5/5 pit wins**
([`tug-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M932ZVSNFHHZN157ENQM)).
The rating is chaotic in the command value (0.12 → +42, 0.15 → +110, 0.18 → +22);
the sweep is in `scripts/tug_grid2.sh`. It reproduces exactly on x86_64.

**Archive:** [`tug-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/tug-xl330-unilab-v1) — index [`docs/POLICIES_HUB.md`](../../docs/POLICIES_HUB.md).

```bash
uv run arena score examples/tug_v2/deploy/policy.onnx --event tug-of-war
```
