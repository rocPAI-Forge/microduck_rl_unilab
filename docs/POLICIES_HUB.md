# Published policies hub

Canonical ONNX archive for UniLab-trained MicroDuck policies:

**[alexhegit/microduck-policies](https://huggingface.co/alexhegit/microduck-policies)**

Legacy one-policy Hub repos (e.g. `alexhegit/microduck-sprint-dense2-rocm`) stay up for Arena leaderboard links. Prefer the monorepo for downloads and for citing a stable path.

Arena scores and entry history remain in [`ARENA.md`](ARENA.md). This page is the **archive index**, not the scoreboard.

## Naming

```text
{stem}-{servo}-{trainer}-v{N}
```

| Field | Meaning | Examples |
|---|---|---|
| `stem` | What the policy does | `sprint-dense2`, `sitstand`, `pirouette180` |
| `servo` | Motor / BAM set | `xl330` (stock Pollen), `hd1910` (FT) |
| `trainer` | Training stack | `unilab` (this repo); later maybe `isaac` / `mjwarp` |
| `vN` | Revision of that combo | `v1`, `v2` |

Old `*-rocm` Hub names meant “UniLab on ROCm against **xl330** params”. The monorepo drops `rocm` from the ID and uses `-xl330-unilab-`.

Download:

```text
https://huggingface.co/alexhegit/microduck-policies/resolve/main/policies/{id}/{id}.onnx
```

Machine-readable index on the Hub: [`manifest.json`](https://huggingface.co/alexhegit/microduck-policies/blob/main/manifest.json).  
Full legacy map: [`LEGACY_REDIRECTS.md`](https://huggingface.co/alexhegit/microduck-policies/blob/main/LEGACY_REDIRECTS.md).

## This repo → hub (xl330)

Policies below were trained / exported from **this** tree (`microduck_rl_unilab`). Servo field is `xl330`.

| Hub ID | Role | Local source (typical) | Legacy Hub mirror |
|---|---|---|---|
| [`sprint-dense2-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-dense2-xl330-unilab-v1) | Arena sprint-2m | [`examples/dense_sprint/`](../examples/dense_sprint/) | [`microduck-sprint-dense2-rocm`](https://huggingface.co/alexhegit/microduck-sprint-dense2-rocm) |
| [`sprint-race-straight-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-race-straight-xl330-unilab-v1) | Arena sprint-2m (`-rocm` weights) | [`examples/sprint_race_straight/`](../examples/sprint_race_straight/), race v2+ | [`microduck-sprint-race-straight-rocm`](https://huggingface.co/alexhegit/microduck-sprint-race-straight-rocm) |
| [`sprint-race-straight-xl330-unilab-v2`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-race-straight-xl330-unilab-v2) | Alternate sprint checkpoint | same family | [`microduck-sprint-race-straight`](https://huggingface.co/alexhegit/microduck-sprint-race-straight) |
| [`sprint-straight-cmd-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-straight-cmd-xl330-unilab-v1) | Cmd-following sprint | [`examples/sprint_straight_cmd/`](../examples/sprint_straight_cmd/) | [`microduck-sprint-straight-cmd`](https://huggingface.co/alexhegit/microduck-sprint-straight-cmd) |
| [`sprint-stand-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-stand-xl330-unilab-v1) | Walk + stand still | [`examples/sprint_stand/`](../examples/sprint_stand/) | [`microduck-sprint-stand`](https://huggingface.co/alexhegit/microduck-sprint-stand) |
| [`sprint-head-upright-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sprint-head-upright-xl330-unilab-v1) | Sprint, head upright | [`examples/sprint_head_upright/`](../examples/sprint_head_upright/) | [`microduck-sprint-head-upright`](https://huggingface.co/alexhegit/microduck-sprint-head-upright) |
| [`hill-dense2-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/hill-dense2-xl330-unilab-v1) | Arena hill-climb | [`examples/dense_hill/`](../examples/dense_hill/) / hill v2 family | [`microduck-hill-dense2-rocm`](https://huggingface.co/alexhegit/microduck-hill-dense2-rocm) |
| [`hill-race-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/hill-race-xl330-unilab-v1) | Arena hill (`-rocm`) | [`examples/hill_race/`](../examples/hill_race/), [`hill_v2/`](../examples/hill_v2/) | [`microduck-hill-race-rocm`](https://huggingface.co/alexhegit/microduck-hill-race-rocm) |
| [`hill-race-xl330-unilab-v2`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/hill-race-xl330-unilab-v2) | Alternate hill checkpoint | same family | [`microduck-hill-race`](https://huggingface.co/alexhegit/microduck-hill-race) |
| [`heist-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/heist-xl330-unilab-v1) | Sock heist | [`examples/heist/`](../examples/heist/) | [`microduck-heist`](https://huggingface.co/alexhegit/microduck-heist) |
| [`heist-stopgo-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/heist-stopgo-xl330-unilab-v1) | Heist stop/go | [`examples/heist_v2/`](../examples/heist_v2/), race v4 family | [`microduck-heist-stopgo-rocm`](https://huggingface.co/alexhegit/microduck-heist-stopgo-rocm) |
| [`heist-peak-hunt-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/heist-peak-hunt-xl330-unilab-v1) | Heist peak-hunt | [`examples/heist_peak_hunt/`](../examples/heist_peak_hunt/) | [`microduck-heist-peak-hunt-rocm`](https://huggingface.co/alexhegit/microduck-heist-peak-hunt-rocm) |
| [`roller-sprint-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/roller-sprint-xl330-unilab-v1) | Roller sprint-2m | [`examples/roller_sprint/`](../examples/roller_sprint/), [`roller_v4/`](../examples/roller_v4/) | [`microduck-roller-sprint`](https://huggingface.co/alexhegit/microduck-roller-sprint) |
| [`tug-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/tug-xl330-unilab-v1) | Tug of war (`-rocm`) | [`examples/tug/`](../examples/tug/), [`tug_v2/`](../examples/tug_v2/) | [`microduck-tug-rocm`](https://huggingface.co/alexhegit/microduck-tug-rocm) |
| [`tug-xl330-unilab-v2`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/tug-xl330-unilab-v2) | Alternate tug checkpoint | same family | [`microduck-tug`](https://huggingface.co/alexhegit/microduck-tug) |
| [`sitstand-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/sitstand-xl330-unilab-v1) | Sit / stand talent | [`examples/sitstand/`](../examples/sitstand/) | [`microduck-sitstand`](https://huggingface.co/alexhegit/microduck-sitstand) |
| [`roulade-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/roulade-xl330-unilab-v1) | Forward roulade | [`examples/roulade/`](../examples/roulade/) | [`microduck-roulade`](https://huggingface.co/alexhegit/microduck-roulade) |
| [`domino-ducks-xl330-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/domino-ducks-xl330-unilab-v1) | Got a Talent troupe | [`examples/tumble/`](../examples/tumble/) + talent timeline | [`microduck-domino-ducks`](https://huggingface.co/alexhegit/microduck-domino-ducks) |

Local paths are the usual training/export dirs; the ONNX bytes on the Hub may be a remapped Arena export. When in doubt, compare SHA-256 to `manifest.json` on the Hub.

## Related: HD1910 (other repo)

FT / HD1910 policies are trained in **`microduck_ft_unilab`**, not this tree. They still live in the same Hub monorepo:

| Hub ID | Role |
|---|---|
| [`walk-sim-v1-hd1910-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/walk-sim-v1-hd1910-unilab-v1) | HD1910 walk baseline |
| [`walk-wet-yaw-trim-hd1910-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/walk-wet-yaw-trim-hd1910-unilab-v1) | Walk candidate wet-yaw-trim |
| [`pirouette180-hd1910-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/pirouette180-hd1910-unilab-v1) | DancePirouette180 |
| [`pirouette360-hd1910-unilab-v1`](https://huggingface.co/alexhegit/microduck-policies/tree/main/policies/pirouette360-hd1910-unilab-v1) | DancePirouette360 |

## Maintenance

- **Authority:** Hub `manifest.json` (full list + hashes).
- **This doc:** links for policies that matter to `microduck_rl_unilab` contributors; refresh when a new Arena export is published to the monorepo.
- **Do not** treat Arena entry names (`*-rocm`) as the servo field — use the monorepo ID.
