# Microduck Arena

[Microduck Arena](https://huggingface.co/spaces/pollen-robotics/microduck-arena)
races Microduck policies server-side. It takes the same ONNX contract as
`robotd` and as this repo's exports (`scripts/export_policy.py`): 61
observations, 14 joint position targets, 50 Hz. Every `examples/*/deploy*/policy.onnx`
loads there unchanged.

Canonical ONNX copies (and the `{stem}-{servo}-unilab-vN` naming) live in
[alexhegit/microduck-policies](https://huggingface.co/alexhegit/microduck-policies).
Map Arena / legacy Hub names to archive IDs in [`POLICIES_HUB.md`](POLICIES_HUB.md).
This page keeps **scores and entry history**; the hub doc is the download index.

## Entries

| Event | Entry | Policy | Score |
|---|---|---|---|
| 2 m Sprint | [`sprint-race-straight-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M975RYXDWMFM1K8YXWJ3) | [`examples/dense_sprint/`](../examples/dense_sprint/) (v4 dense pick, remapped 2.2–3.0) | 1.354 s, 5/5 |
| 2 m Sprint | [`sprint-race-straight-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M901WQAN76QJ1ATHGQKE) (prior) | [`examples/sprint_race_v4/`](../examples/sprint_race_v4/) (race_v2 remapped 2.2–3.0) | 1.384 s, 5/5 |
| 2 m Sprint | [`sprint-race-straight-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M8VVJ9EBMFV602GZ5Y98) (prior) | [`examples/sprint_race_v2/`](../examples/sprint_race_v2/) | 1.403 s, 5/5 |
| 2 m Sprint | [`sprint-race-straight-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M8EW74ZW0J4SBM9WW2CT) (prior) | [`examples/sprint_race_straight/`](../examples/sprint_race_straight/) | 1.411 s, 5/5 |
| 2 m Sprint | [`sprint-head-upright-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M8EGZDY83CFT2H7WCN30) | `examples/sprint_head_upright/model_14500` | 1.587 s, 5/5 |
| 2 m Sprint | [`sprint-stand-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M8EE2Y3DECSJM6B6K11D) | `examples/sprint_stand/deploy` | 1.997 s, 5/5 |
| 1.5 m Hill Climb | [`hill-race-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M96CSDEJNDXDFKNR15G6) | [`examples/hill_v2/`](../examples/hill_v2/) | 1.381 s, 5/5 |
| 1.5 m Hill Climb | [`hill-race-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M902D6MTPRGH4VMCNDK2) (prior) | [`examples/hill_race_v2/`](../examples/hill_race_v2/) (remap 1.6–2.4) | 1.394 s, 5/5 |
| 1.5 m Hill Climb | [`hill-race-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M8VM96BK4QDA1E5K976A) (prior) | [`examples/hill_race/`](../examples/hill_race/) | 1.409 s, 5/5 |
| 1.5 m Hill Climb | [`hill-straight-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M8EKM08NK8R31764CB5J) (prior) | `examples/sprint_straight_cmd/model_32250` | 2.048 s, 5/5 |
| 6 m Sock Heist | [`heist-stopgo-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M95T9D3642VEKP15VYJX) | [`examples/heist_race_v4/`](../examples/heist_race_v4/) (race_v2 gait, stop/go in its own race task) | 9.670 s, 5/5 |
| 6 m Sock Heist | [`heist-stopgo-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M8VQWBQNSAFZJG642CAD) (prior) | [`examples/heist_v2/`](../examples/heist_v2/) | 13.231 s, 5/5 |
| 6 m Sock Heist | [`heist-stopgo-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M8F0CH7QB5B3H5F6PQBT) (prior) | [`examples/heist/`](../examples/heist/) | 13.516 s, 5/5 |
| 6 m Sock Heist | [`heist-sprint-stand-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M8EKPPSCM4S3DXNPFP3Q) | `examples/sprint_stand/deploy` | 25.268 s, 5/5 |
| 2 m Roller Sprint | [`roller-sprint-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M97FG6NVDB0HCDAST41A) | [`examples/roller_v4/`](../examples/roller_v4/) (own race_v2 gait on roller keyframe) | 1.985 s, 5/5 |
| 2 m Roller Sprint | [`roller-sprint-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M8WKNWWHG84AA3HYZH74) (prior) | [`examples/roller_sprint/`](../examples/roller_sprint/) (Hub bootstrap) | 3.527 s, 5/5 |
| Tug of War | [`tug-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M932ZVSNFHHZN157ENQM) | [`examples/tug_v2/`](../examples/tug_v2/) (race gait, command remapped, NaN-safe) | +109.9 cm, 5/5 pit wins |
| Tug of War | [`tug-rocm`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M8WV14KMXNRFARPX7PFY) (prior) | [`examples/tug/`](../examples/tug/) (hill-race gait) | +9.4 cm |
| Got a Talent | [`The Last Pirouette`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01MAX4J5BE59VJETD288BM) | `examples/pirouette_finale/deploy` plus two borrowed back rows | voted |
| Got a Talent | [`pirouette-soloist`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01MAV2G1YA9PF0PP11VY69) | `examples/pirouette_troupe/deploy` plus two borrowed back rows | off the voting board since 2026-12-28 |
| Got a Talent | [`domino-ducks`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01M8VCCZYV7WCKF6Q2NZS1) | `examples/tumble/deploy` plus face-off back row | off the voting board since 2026-12-27 |

Entry names above are **Arena / legacy Hub mirrors** (often `*-rocm`). Canonical
ONNX IDs look like `sprint-dense2-xl330-unilab-v1` — full map in
[`POLICIES_HUB.md`](POLICIES_HUB.md).

The Arena's times reproduce on x86_64 Linux, so a local `arena score` here gives
the board's number (both sprint entries scored the same on the Space).

The sprint sweeps forward commands 0.20-1.20 m/s and keeps the best. Our
command-following walks race at about 1 m/s there. Two race-specific runs:

- `microduck_sprint_race_flat` resumed `sprint_head_upright` with the
  speed-tracking term off: it ran flat out at every command but no faster
  (best 1.646 s). Not entered.
- `microduck_sprint_race_straight_flat` resumed `sprint_speed_1p68`, which
  finishes in 1.42 s but turns into the 0.8 m lane's wall on 3 of 5 starts,
  under heading and cross-track terms at its own 1.65-2.20 m/s commands
  (with speed tracking off at the Arena's commands, it learned to stand
  still). `scripts/remap_onnx_command.py` maps the Arena's 0.20-1.20 onto
  1.65-2.20 inside the ONNX. 1.411 s, 5/5 was the first sprint entry.
- `microduck_sprint_race_v2_flat` resumes that race gait at 1.8-2.4 m/s with
  stronger lane-hold: 1.403 s, 5/5 after remap.
- `microduck_hill_race_flat` resumes the race gait on an 8° gravity-tilt
  scene (Arena `hill-climb-1m5`) at 1.2-1.8 m/s, remapped from 0.15-1.0:
  1.409 s, 5/5 (was 2.048 s on a flat `sprint_straight_cmd`).

The Sock Heist is red light, green light (stop within 0.4 s of a zero command,
then move less than 3 cm). `microduck_heist_flat` resumed `sprint_stand` with
the command re-drawn every 0.6-3.0 s and stillness rewarded on a zero command:
13.5 s against `sprint_stand`'s 25.3 s. `microduck_heist_v2_flat` tightens the
light timings and stillness: 13.231 s, 5/5.

## Got a Talent: The Last Pirouette

The entry on the voting board since 2026-12-28.
`arena_entries/pirouette_finale/make_timeline.py` writes `timeline.json`: the
front three walk on in a V, look round and nod, roll forward one after another,
and only at the end spin one 360 together and hold the lunge. Three tumble and
two sitstand ducks play behind.

```bash
uv run --no-sync scripts/compose_onnx_moves.py \
  --stand examples/velstand_getup/deploy/policy.onnx \
  --move <pirouette360>/policy.onnx examples/roulade/deploy/policy.onnx \
  --steered examples/sprint_stand/deploy/policy.onnx \
  --output examples/pirouette_finale/deploy/policy.onnx
```

The sixth body command picks the move (0 stand, 1 360, 2 roulade, 3 walk);
`--steered` policies keep the command, so the walk gets its velocity. The turn
takes two starts of the 360, and the closing lunge is where the 360 settles when
it is not released. Timings were searched for seed 1. Not tried on hardware.

## Got a Talent: Pirouette soloist

The voting board holds each user's latest finished entry, so this one replaced
Domino ducks there (rank 30 of 43, 8 votes in 40 showings at the time).
Withdrawing it on its Arena page brings Domino ducks back.

`arena_entries/pirouette/make_timeline.py` writes `timeline.json`: a soloist and
two flanks (the entry itself, `"self"`), with three tumble and two sitstand ducks
borrowed behind them. The policy is composed from the get-up stand and the two
pirouettes; the sixth body command picks one (0 stand, 1 360, 2 180):

```bash
uv run --no-sync scripts/compose_onnx_moves.py \
  --stand examples/velstand_getup/deploy/policy.onnx \
  --move <pirouette360>/policy.onnx <pirouette180>/policy.onnx \
  --output examples/pirouette_troupe/deploy/policy.onnx
```

The pirouettes come from `alexhegit/microduck-dance-pirouette360` and `-180`.
They were trained on HD1910 servo parameters and do not work alone on the Arena's
XL330 model; switching in from the stand, each spin turns about 110-180°. Spin
timings were searched for seed 1, the only seed Got a Talent scores: the three
front ducks stay up there, but the soloist fell on 7 of 12 other seeds. Not tried
on hardware.

## Got a Talent: Domino ducks

`arena_entries/talent/make_timeline.py` writes `timeline.json`: eight ducks on
the stage, one policy each.

- Three tumble ducks (the entry itself, `"self"`): `twist = [-1, 0, 0]` holds
  the tumble policy curled up; releasing to zeros sets off one sideways tumble
  about 0.2 s later, and it can be set off again after about 3 s.
- Two roulade ducks: the roulade policy rolls forward once, at the start, and
  no command delays it.
- Two sitstand ducks: `twist[0]` is the sit flag.
- One sprint_stand walker: from standing it needs 0.3 m/s; 0.2 m/s does not
  start a step.

A troupe borrows other ducks from public Hub repos pinned to a commit, so the
roulade, sitstand and walker policies are still published as one-policy mirrors
(`alexhegit/microduck-roulade`, `-sitstand`, `-sprint-stand`) for Arena pins.
The same weights are also under
[alexhegit/microduck-policies](https://huggingface.co/alexhegit/microduck-policies)
as `roulade-xl330-unilab-v1`, `sitstand-xl330-unilab-v1`, and
`sprint-stand-xl330-unilab-v1` (see [`POLICIES_HUB.md`](POLICIES_HUB.md)).

## Tools

Install the Arena once (its own environment; the vendored meshes and reference
policy come with the Space snapshot):

```bash
uv run --no-sync python -c "from huggingface_hub import snapshot_download; \
  snapshot_download('pollen-robotics/microduck-arena', repo_type='space', local_dir='../microduck-arena')"
cd ../microduck-arena && uv sync
uv run arena score ../microduck_rl_unilab/examples/sprint_stand/deploy/policy.onnx --event sprint-2m
```

Play a stage with local ONNX files (the Arena itself only borrows from the Hub),
then render the trace on this repo's visual model (the Arena's stage model is
collision geometry only):

```bash
cd ../microduck-arena && uv run python ../microduck_rl_unilab/scripts/arena_stage_preview.py \
  ../microduck_rl_unilab/arena_entries/talent/timeline.json \
  --policies tumble.onnx tumble.onnx tumble.onnx roulade.onnx roulade.onnx \
             sitstand.onnx sitstand.onnx sprint_stand.onnx \
  --trace-out /tmp/talent.npz
cd ../microduck_rl_unilab && MUJOCO_GL=egl uv run --no-sync python scripts/render_arena_trace.py \
  /tmp/talent.npz --video arena_entries/talent/preview.mp4
```

### Publish

New policies go to the collection
[alexhegit/microduck-policies](https://huggingface.co/alexhegit/microduck-policies)
and are entered from there: the Arena takes `owner/repo:path/to/file.onnx`, pinned to a
commit. IDs are `{stem}-{servo}-{trainer}-vN` ([`POLICIES_HUB.md`](POLICIES_HUB.md)).
Run `hf auth login` with a write token first.

```bash
# 1. see what would be written and submitted
uv run --no-sync scripts/arena_publish.py <policy.onnx> \
  --policy-id sprint-race-straight-xl330-unilab-v3 --event sprint-2m \
  --description "What changed and the local score." --enter --dry-run
# 2. the same command without --dry-run publishes and enters
```

One commit adds the ONNX and its README and updates the collection's `manifest.json` and
index. The script refuses to change the weights behind an existing ID. Without `--enter`
it only archives.

- `--repo <user>/<name>` also writes a one-policy mirror that points back to the
  collection. A repo already marked as a mirror is refused without `--policy-id`.
- `scripts/overnight_arena.py` publishes to the collection, taking the next `vN` of each line.
- **Got a Talent needs `--repo`**: the Arena reads `timeline.json` from the repo root.
- The Arena checks the rig from a root `manifest.json` that describes one robot. The
  collection's does not, so a policy sent to the wrong rig's event is raced, not refused.
- Keep the existing one-policy repos: past entries and the talent timelines point at
  their commits.

Checked without submitting: the Arena's own `fetch_policy` resolves collection paths for
the sprint, hill, heist, roller and tug events. The first entries submitted by
collection path, on 2026-12-27:
[`hill-dense-xl330-unilab-v1`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01MAVGN10XXW5HYXBRGT5S)
(1.389 s, 5/5) and
[`sprint-cont-xl330-unilab-v1`](https://huggingface.co/spaces/pollen-robotics/microduck-arena#/r/01MAVGQXRA1PS1GV86SKE2)
(1.398 s, 5/5).

### ONNX tools and what they bought

- `scripts/remap_onnx_command.py`: maps the event's command onto a policy's training
  band. A linear remap also moves a zero command, so for the Sock Heist wrap it with
  `scripts/compose_onnx_switch.py --move remapped.onnx --stand raw.onnx`, which keeps
  `|cmd| < 0.01` on the unremapped policy.
- `scripts/compose_onnx_switch.py`: one ONNX that runs one policy on a zero command and
  another otherwise. A stand policy cannot stop the race gait within the Heist's 0.4 s,
  so race+stand composites were caught at the first red light.
- `scripts/onnx_sanitize.py`: NaN -> 0 and clipping on observations and targets. In a
  Tug rating a fallen duck answering a non-finite target loses the bout as a fault
  (-200 cm); `--action-clip 20` removes that without changing the gait.
- `scripts/onnx_to_checkpoint.py`: an exported ONNX back to an rsl_rl checkpoint, to
  fine-tune a public policy (it folds the normalizer's eps into the first layer).
- `scripts/arena_speed_diag.py`: mean trunk speed of two policies on the Arena runner.
- `scripts/tug_grid2.sh`, `scripts/race_remap_sweep.sh`: remap sweeps against
  `arena score`; `scripts/overnight_arena.py`: a training queue that scores every
  checkpoint and enters a gate-passing one.

Arena scores move a lot between neighbouring weights (Heist 15.3 s at 17250, 9.67 s at
17499, seeds lost one iteration later), and continued training in UniLab usually made
them worse. The gains came from remaps, the sanitizer, sweeps, and picking checkpoints
by Arena score (`scripts/overnight_arena.py` dense / lights / roller / improve plans).
The roller rig needs its own home keyframe
(`assets/robots/microduck/rollers/locomotion_task_rollers.xml`): the legs keyframe left
its four passive wheel joints out, so every episode started from all-zero joints;
`roller_sprint_v4` with that keyframe entered at 1.985 s.
