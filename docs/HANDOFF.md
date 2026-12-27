# Handoff: Microduck Arena (2026-12-19)

Working machine from now on: **AIG-PM** (`amd@10.170.34.126`), repo at `/DATA/Repo/MicroDuck/microduck_rl_unilab`,
Arena at `/DATA/Repo/MicroDuck/microduck-arena`. GPU for training: R9700 (gfx1201), `HIP_VISIBLE_DEVICES=0`.
Conversation history: `~/DATA/agent-history/89eba420-67db-41e7-b201-b7eaf3029b16/` (transcript + compaction segments).

## Hub policies

- **Canonical archive:** [alexhegit/microduck-policies](https://huggingface.co/alexhegit/microduck-policies)
  (`{stem}-{servo}-unilab-vN`, e.g. `sprint-dense2-xl330-unilab-v1`).
- **Index in this repo:** [`docs/POLICIES_HUB.md`](POLICIES_HUB.md) /
  [`docs/POLICIES_HUB.zh.md`](POLICIES_HUB.zh.md).
- Legacy one-policy repos (`alexhegit/microduck-*-rocm`, etc.) remain for Arena
  leaderboard pins; treat them as mirrors. Publish flow (Arena + archive):
  [`docs/ARENA.md`](ARENA.md#publish).

## Environment on AIG-PM

- `uv sync` done in both repos. `torch 2.11.0+rocm7.2`; device 0 under `HIP_VISIBLE_DEVICES=0` is the R9700.
- `arena score` reproduces the board (checked: `dense_sprint3` = 1.338 s, 5/5).
- Hugging Face token present in `~/.cache/huggingface/token` (needed for `arena_publish.py --enter`).
- Long jobs go under `systemd-run --user` (see `scripts/overnight_arena.py`).

## Board (Arena, public read API)

- Overall: we are **#13, 860 pts** (checked 2026-12-15). #8 was 1185 pts on 2026-12-09.
- Standings API: `GET /api/standings`; per event: `GET /api/events/<event>/leaderboard`.
- Our entries (per-person rank as of 2026-12-15):

| Event | Ours | Run ID | Rank | Leader |
|---|---|---|---|---|
| sprint-2m | 1.338 s (`dense_sprint3`) | 01M9B7QJRYQXAQY79TFAWJ | #48 | 0.816 s |
| hill-climb-1m5 | 1.381 s (`hill_v2`) | 01M96CSDEJNDXDFKNR15G6 | #26 | 0.737 s |
| sock-heist-6m | 9.232 s (`dense_heist2`) | 01M989YH6DKY9CHV6GNKA9 | #16 | 4.753 s |
| roller-sprint-2m | 1.985 s (`roller_v4`) | 01M97FG6NVDB0HCDAST41A | #28 | 0.884 s |
| tug-of-war | +109.9 cm (`tug_v2`) | 01M932ZVSNFHHZN157ENQM | #37 | +169.0 cm |
| got-a-talent | domino-ducks, 7 votes | — | #35 | 20 votes-score |

## Scoring facts (from `arena/points.py`)

- Podium (top 3 per event, per person): 250 / 150 / 100, paid while held.
- Cup: champion 250, final 150, semi 100.
- Each counted run: 10 pts, max 3 per day. The day is the **UTC** date (resets 08:00 Beijing time).
- First entry in an event: 100. Personal best: 25 (once per event).
- Talent ballot: 2 pts, max 20 per day, 7-day window. Do not script votes.
- Identical policy bytes re-submitted to the same event are deduplicated by the server (`already_entered: true`); they do not produce a new run. Re-submitting is not a way to earn run points.

## What is pending

1. Nothing new is ready to submit: every `examples/*/scores/best.json` is either already on the board or worse.
2. Points gap to #8 (~325 pts at last check). Options from the discussion:
   - Talent podium (250 / 150 / 100) — needs a new show or votes; needs explicit approval before publishing.
   - Three real, new runs per UTC day (30 pts/day) — needs genuinely new policies.
   - Check the weekly cup; champion is 250.
3. Failed attempts since the last entries (do not repeat without new ideas):
   - Roller continuation from the 1.985 peak (`roller_v5`): no 5/5 checkpoint.
   - Roller fresh from `sprint_race_v2` (`roller_v6`): no 5/5 checkpoint.
   - Heist peak hunt around 16850–16925 (`heist_peak_hunt`): best 9.41.
   - Heist fresh dense (`dense_heist3`): best 12.025.
   - Sprint continuation (`sprint_v4`, `dense_sprint2`): best 1.377–1.398.

## Commands

```bash
# Score one policy on the Arena (on AIG-PM)
cd /DATA/Repo/MicroDuck/microduck-arena && .venv/bin/arena score ../microduck_rl_unilab/examples/<tag>/deploy/policy.onnx --event sprint-2m

# Publish (no entry) / publish and enter
cd /DATA/Repo/MicroDuck/microduck_rl_unilab && uv run --no-sync scripts/arena_publish.py <onnx> --policy-id <stem>-xl330-unilab-vN --event <event> [--enter] [--dry-run]

# Overnight queue (plans: overnight | dense | lights | roller | improve | night)
systemd-run --user --unit=arena-<x> --collect --working-directory="$(pwd)" \
  --setenv=MUJOCO_GL=egl --setenv=HIP_VISIBLE_DEVICES=0 --setenv=CUDA_VISIBLE_DEVICES=0 \
  $(which uv) run --no-sync python scripts/overnight_arena.py --plan night --deadline 08:00
```

## Repo state

- Branch `arena-weekend`. Latest commits: `4ecd659` (night plan), `0fdc4be` (docs + PR #42 merge source), `be39a45` on `main` (merge of PR #42).
- Hub restore done: `alexhegit/microduck-sprint-race-straight-rocm` `policy.onnx` matches `dense_sprint3` (1.338 s).
  Same lineage is archived as `sprint-race-straight-xl330-unilab-v1` (and related
  IDs) under [alexhegit/microduck-policies](https://huggingface.co/alexhegit/microduck-policies);
  see [`POLICIES_HUB.md`](POLICIES_HUB.md).
- `logs/` and `examples/` checkpoints are copied to AIG-PM. New checkpoints produced there stay there unless synced back.
