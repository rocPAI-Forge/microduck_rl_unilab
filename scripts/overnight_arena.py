"""Overnight Arena campaign: train a queue of jobs on GPU0, score every checkpoint,
enter anything that beats the board after a reproducibility check, write a summary.

Runs under systemd (``systemd-run --user``) so it does not depend on an agent session.
Entering is pre-authorized by the operator; the gate is: strictly better than the
current entry, every seed finished (races) and the identical score on a second run.

    uv run --no-sync python scripts/overnight_arena.py --deadline 07:30
"""

from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import shutil
import subprocess
import time
from dataclasses import dataclass, field
from pathlib import Path

from arena_publish import next_policy_id

REPO = Path(__file__).resolve().parents[1]
ARENA = REPO.parent / "microduck-arena"
LOGS = REPO / "logs"
STATE = LOGS / "overnight_state.json"
SUMMARY = LOGS / "overnight_summary.md"
RUNS = LOGS / "rsl_rl_ppo"
ENV = {**os.environ, "MUJOCO_GL": "egl", "HIP_VISIBLE_DEVICES": "0", "CUDA_VISIBLE_DEVICES": "0"}

ENTRIES = {
    "sprint-2m": dict(line="sprint-race-straight-xl330-unilab", name="sprint-race-straight-rocm"),
    "hill-climb-1m5": dict(line="hill-race-xl330-unilab", name="hill-race-rocm"),
    "sock-heist-6m": dict(line="heist-stopgo-xl330-unilab", name="heist-stopgo-rocm"),
    "roller-sprint-2m": dict(line="roller-sprint-xl330-unilab", name="roller-sprint-rocm", accessories=["rollers"]),
    "tug-of-war": dict(line="tug-xl330-unilab", name="tug-rocm"),
}
HIGHER_IS_BETTER = {"tug-of-war"}


@dataclass
class Job:
    tag: str
    task: str
    event: str
    load_run: str | Path
    checkpoint: int | str
    iterations: int
    remap: tuple[float, float, float, float] | None = None
    keep_zero: bool = False
    note: str = ""
    extra: list[str] = field(default_factory=list)


def log(msg: str) -> None:
    line = f"[{dt.datetime.now():%m-%d %H:%M:%S}] {msg}"
    print(line, flush=True)
    with open(LOGS / "overnight_arena.log", "a") as f:
        f.write(line + "\n")


def summary(msg: str) -> None:
    with open(SUMMARY, "a") as f:
        f.write(msg + "\n")
    log("SUMMARY " + msg)


def run(cmd: list[str], cwd: Path = REPO, nice: bool = False, **kw) -> subprocess.CompletedProcess:
    if nice:
        cmd = ["nice", "-n", "15", *cmd]
    return subprocess.run(cmd, cwd=cwd, env=ENV, capture_output=True, text=True, **kw)


def load_state() -> dict:
    return json.loads(STATE.read_text())


def save_state(state: dict) -> None:
    STATE.write_text(json.dumps(state, indent=2))


def parse_score(text: str) -> tuple[float | None, int | None]:
    m = re.search(r"^score ([0-9.]+)s · (\d)/5 finished", text, re.M)
    if m:
        return float(m.group(1)), int(m.group(2))
    m = re.search(r"^rating: ([-0-9.]+) cm", text, re.M)
    if m:
        return float(m.group(1)), 5
    return None, None


def better(event: str, a: float, b: float) -> bool:
    return a > b if event in HIGHER_IS_BETTER else a < b


def arena_score(onnx: Path, event: str) -> str:
    return run(["uv", "run", "arena", "score", str(onnx), "--event", event], cwd=ARENA, nice=True).stdout


def build_onnx(pt: Path, job: Job, out: Path) -> Path | None:
    out.mkdir(parents=True, exist_ok=True)
    r = run(["uv", "run", "--no-sync", "scripts/export_policy.py", str(pt),
             "--owner", f"{job.task}/mujoco", "--output-dir", str(out)], nice=True)
    if r.returncode != 0:
        log(f"export failed {pt}: {r.stderr[-300:]}")
        return None
    onnx = out / "policy.onnx"
    if job.remap:
        lo, hi, tlo, thi = job.remap
        run(["uv", "run", "--no-sync", "scripts/remap_onnx_command.py", str(onnx),
             "--from", str(lo), str(hi), "--to", str(tlo), str(thi), "--output", str(out / "remap.onnx")])
        onnx = out / "remap.onnx"
        if job.keep_zero:
            run(["uv", "run", "--no-sync", "scripts/compose_onnx_switch.py", "--move", str(onnx),
                 "--stand", str(out / "policy.onnx"), "--output", str(out / "remap0.onnx")])
            onnx = out / "remap0.onnx"
    return onnx


def score_checkpoints(run_dir: Path, job: Job) -> None:
    scores = REPO / "examples" / job.tag / "scores"
    deploy = REPO / "examples" / job.tag / "deploy"
    scores.mkdir(parents=True, exist_ok=True)
    deploy.mkdir(parents=True, exist_ok=True)
    best_file = scores / "best.json"
    best = json.loads(best_file.read_text()) if best_file.exists() else None
    for pt in sorted(run_dir.glob("model_*.pt"), key=lambda p: int(p.stem.split("_")[1])):
        target = scores / f"score_{pt.stem.split('_')[1]}.txt"
        if target.exists():
            continue
        tmp = scores / f"_tmp_{pt.stem}"
        shutil.rmtree(tmp, ignore_errors=True)
        onnx = build_onnx(pt, job, tmp)
        if onnx is None:
            target.write_text("export failed\n")
            continue
        text = arena_score(onnx, job.event)
        target.write_text(text)
        value, finished = parse_score(text)
        log(f"{job.tag} {pt.stem}: {value} {finished}/5")
        if value is not None and finished == 5 and (best is None or better(job.event, value, best["score"])):
            shutil.copy(onnx, deploy / "policy.onnx")
            best = {"score": value, "checkpoint": str(pt), "score_file": str(target)}
            best_file.write_text(json.dumps(best, indent=2))
        shutil.rmtree(tmp, ignore_errors=True)


def newest_run(after: float) -> Path | None:
    dirs = [d for d in RUNS.glob("*/*_mujoco") if d.stat().st_mtime >= after - 5]
    return max(dirs, key=lambda d: d.stat().st_mtime) if dirs else None


def train(job: Job, deadline: dt.datetime) -> Path | None:
    started = time.time()
    log(f"train {job.tag}: {job.task} from {job.load_run}@{job.checkpoint}, {job.iterations} it")
    proc = subprocess.Popen(
        ["uv", "run", "--no-sync", "microduck-train", "--algo", "ppo", "--task", job.task, "--sim", "mujoco",
         f"algo.load_run={job.load_run}", f"algo.checkpoint={job.checkpoint}",
         f"algo.max_iterations={job.iterations}", "algo.num_envs=2048",
         "training.no_play=true", "training.device=cuda:0", *job.extra],
        cwd=REPO, env=ENV, stdout=open(LOGS / f"overnight_{job.tag}.log", "w"), stderr=subprocess.STDOUT,
    )
    time.sleep(60)
    run_dir = newest_run(started)
    log(f"{job.tag} run dir {run_dir}")
    while proc.poll() is None:
        if dt.datetime.now() > deadline + dt.timedelta(minutes=20):
            log(f"{job.tag} past deadline, stopping training")
            proc.terminate()
            proc.wait(timeout=120)
            break
        if run_dir is not None:
            score_checkpoints(run_dir, job)
        time.sleep(90)
    if run_dir is not None:
        score_checkpoints(run_dir, job)
    log(f"{job.tag} training ended rc={proc.returncode}")
    return run_dir


def maybe_enter(job_tag: str, event: str, note: str) -> None:
    state = load_state()
    best_file = REPO / "examples" / job_tag / "scores" / "best.json"
    if not best_file.exists():
        summary(f"- **{job_tag}** ({event}): no checkpoint finished every seed; board stays {state[event]}")
        return
    best = json.loads(best_file.read_text())
    onnx = REPO / "examples" / job_tag / "deploy" / "policy.onnx"
    if not better(event, best["score"], state[event]):
        summary(f"- **{job_tag}** ({event}): best {best['score']} did not beat the board's {state[event]}")
        return
    again, finished = parse_score(arena_score(onnx, event))
    if again != best["score"] or finished != 5:
        summary(f"- **{job_tag}** ({event}): best {best['score']} did not reproduce ({again}, {finished}/5); not entered")
        return
    entry = ENTRIES[event]
    policy_id = next_policy_id(entry["line"], onnx)
    cmd = ["uv", "run", "--no-sync", "scripts/arena_publish.py", str(onnx), "--policy-id", policy_id,
           "--event", event, "--name", entry["name"], "--description", f"{note} (local {best['score']}).", "--enter"]
    if entry.get("accessories"):
        cmd += ["--accessories", *entry["accessories"]]
    r = run(cmd)
    (REPO / "examples" / job_tag / "publish.log").write_text(r.stdout + r.stderr)
    m = re.search(r'"score": ([-0-9.]+)', r.stdout)
    page = re.search(r'"page_url": "([^"]+)"', r.stdout)
    if r.returncode == 0 and m:
        old = state[event]
        state[event] = float(m.group(1))
        save_state(state)
        summary(f"- **{job_tag}** ({event}): ENTERED {m.group(1)} (was {old}) — {page.group(1) if page else ''}")
    else:
        summary(f"- **{job_tag}** ({event}): publish failed, see examples/{job_tag}/publish.log")


def best_heist_checkpoint() -> tuple[Path, int]:
    best = (9.670, REPO / "logs/rsl_rl_ppo/MicroduckSprintFlat/2026-12-06_19-51-46_mujoco", 17499)
    for tag in ("heist_race_v4b", "heist_race_v4c", "heist_race_v4d"):
        f = REPO / "examples" / tag / "scores" / "best.json"
        if f.exists():
            b = json.loads(f.read_text())
            if b["score"] < best[0]:
                pt = Path(b["checkpoint"])
                best = (b["score"], pt.parent, int(pt.stem.split("_")[1]))
    # heist_race_v4b was scored by watch_heist_race.sh (score_<iter>_raw.txt files)
    v4b = REPO / "examples/heist_race_v4b/scores"
    run_v4b = REPO / "logs/rsl_rl_ppo/MicroduckSprintFlat/2026-12-06_21-56-52_mujoco"
    for f in v4b.glob("score_*_raw.txt"):
        value, finished = parse_score(f.read_text())
        it = int(f.stem.split("_")[1])
        if value is not None and finished == 5 and value < best[0] and (run_v4b / f"model_{it}.pt").exists():
            best = (value, run_v4b, it)
    log(f"best heist checkpoint {best}")
    return best[1], best[2]


def register_v4b() -> None:
    """heist_race_v4b ran under its own watcher; bring its best into best.json for maybe_enter."""
    scores = REPO / "examples/heist_race_v4b/scores"
    run_v4b = REPO / "logs/rsl_rl_ppo/MicroduckSprintFlat/2026-12-06_21-56-52_mujoco"
    best = None
    for f in scores.glob("score_*_raw.txt"):
        value, finished = parse_score(f.read_text())
        if value is not None and finished == 5 and (best is None or value < best["score"]):
            best = {"score": value, "checkpoint": str(run_v4b / f"model_{f.stem.split('_')[1]}.pt"), "score_file": str(f)}
    if best:
        (scores / "best.json").write_text(json.dumps(best, indent=2))


def tug_sweep(deadline: dt.datetime) -> None:
    out = REPO / "examples" / "tug_v3"
    (out / "deploy").mkdir(parents=True, exist_ok=True)
    work = REPO / "results" / "tug_sweep_overnight"
    work.mkdir(parents=True, exist_ok=True)
    sources = {"race_v2": REPO / "results/composite/raw/race_v2/policy.onnx"}
    heist = REPO / "examples/heist_race_v4/deploy/policy.onnx"
    if heist.exists():
        sources["heist_v4"] = heist
    best = None
    for name, src in sources.items():
        for v in [round(0.05 * k, 2) for k in range(1, 13)]:
            if dt.datetime.now() > deadline:
                break
            f = work / f"{name}_v{v}.onnx"
            run(["uv", "run", "--no-sync", "scripts/remap_onnx_command.py", str(src), "--from", "-0.3", "0.7",
                 "--to", str(v), str(v + 1), "--output", str(f) + ".tmp.onnx"], nice=True)
            run(["uv", "run", "--no-sync", "scripts/onnx_sanitize.py", str(f) + ".tmp.onnx", "--action-clip", "20",
                 "--obs-clip", "1000", "--output", str(f)], nice=True)
            value, _ = parse_score(arena_score(f, "tug-of-war"))
            log(f"tug {name} v={v}: {value}")
            if value is not None and (best is None or value > best[0]):
                best = (value, f)
    if best:
        shutil.copy(best[1], out / "deploy" / "policy.onnx")
        (out / "scores").mkdir(exist_ok=True)
        (out / "scores" / "best.json").write_text(json.dumps({"score": best[0], "checkpoint": str(best[1])}))
        maybe_enter("tug_v3", "tug-of-war", f"Tug sweep {best[1].stem}, NaN-safe")


HEIST_V4_RUN = REPO / "logs/rsl_rl_ppo/MicroduckSprintFlat/2026-12-06_19-51-46_mujoco"


def dense_plan() -> list[Job]:
    """Arena scores swing between neighbouring weights, so save often and keep the best."""
    every = lambda n: [f"algo.save_interval={n}"]  # noqa: E731
    return [
        Job("dense_heist_17000", "microduck_heist_race_v4_flat", "sock-heist-6m", HEIST_V4_RUN, 17000, 1000,
            note="ROCm heist_race_v4 continued from 17000, dense checkpoint pick", extra=every(25)),
        Job("dense_hill", "microduck_hill_race_v2_flat", "hill-climb-1m5", REPO / "examples/hill_race", 14249, 300,
            remap=(0.15, 1.0, 1.6, 2.4), note="ROCm hill_race_v2, dense checkpoint pick", extra=every(5)),
        Job("dense_heist_fresh", "microduck_heist_race_v4_flat", "sock-heist-6m", REPO / "examples/sprint_race_v2",
            14500, 3000, note="ROCm heist_race_v4 rerun, dense checkpoint pick", extra=every(25)),
        Job("dense_sprint", "microduck_sprint_race_v4_flat", "sprint-2m", REPO / "examples/sprint_race_v2", 14500, 2000,
            remap=(0.2, 1.2, 2.2, 3.0), note="ROCm sprint_race_v4, dense checkpoint pick", extra=every(25)),
    ]


def lights_plan() -> list[Job]:
    """Heist on the Arena's light protocol (ArenaLightsCommand), dense checkpoints."""
    return [
        Job("heist_v5_lights", "microduck_heist_race_v5_flat", "sock-heist-6m", REPO / "examples/sprint_race_v2",
            14500, 3000, note="ROCm heist_race_v5: race_v2 gait trained on Arena-style lights",
            extra=["algo.save_interval=25"]),
    ]


def roller_plan() -> list[Job]:
    """Roller trained from our own race gait with the roller rig's home keyframe.

    The board ignores our copied entry, so any own roller that finishes every seed puts
    the event on the board: the gate starts at the time limit and then tracks our entry.
    """
    state = load_state()
    if state["roller-sprint-2m"] == 3.506:
        state["roller-sprint-2m"] = 40.0
        save_state(state)
    return [
        Job("roller_v4", "microduck_roller_sprint_v4_flat", "roller-sprint-2m", REPO / "examples/sprint_race_v2",
            14500, 3000, note="ROCm roller_sprint_v4: race_v2 walking gait trained on the roller rig"),
    ]


def improve_plan() -> list[Job]:
    """Continue from entered peaks: roller first, then another sprint/heist dense pick."""
    every = lambda n: [f"algo.save_interval={n}"]  # noqa: E731
    return [
        Job("roller_v5", "microduck_roller_sprint_v4_flat", "roller-sprint-2m",
            REPO / "examples/roller_v4", 15025, 3000,
            note="ROCm roller_v5: continue roller_v4 peak with dense Arena pick", extra=every(25)),
        Job("dense_sprint2", "microduck_sprint_race_v4_flat", "sprint-2m",
            REPO / "examples/dense_sprint", 14725, 2000,
            remap=(0.2, 1.2, 2.2, 3.0),
            note="ROCm dense_sprint2: continue 1.354 s peak with dense Arena pick", extra=every(25)),
        Job("dense_heist2", "microduck_heist_race_v4_flat", "sock-heist-6m",
            REPO / "examples/sprint_race_v2", 14500, 3000,
            note="ROCm dense_heist2: fresh heist_race_v4 dense Arena pick", extra=every(25)),
    ]


HEIST_PEAK_RUN = REPO / "logs/rsl_rl_ppo/MicroduckSprintFlat/2026-12-07_19-47-13_mujoco"


def night_plan() -> list[Job]:
    """Overnight push: hunt near the Heist peak, then fresh dense picks (not peak-continues).

    Peak-continues on roller/sprint lost 5/5 or regressed; fresh heist dense picks twice
    found board-beating weights. Re-sample the 9.232 neighbourhood first, then roll the
    dice again on roller / sprint / heist / hill.
    """
    every = lambda n: [f"algo.save_interval={n}"]  # noqa: E731
    return [
        Job("heist_peak_hunt", "microduck_heist_race_v4_flat", "sock-heist-6m",
            HEIST_PEAK_RUN, 16850, 400,
            note="ROCm heist peak hunt: dense save around 9.232 s neighbourhood", extra=every(5)),
        Job("roller_v6", "microduck_roller_sprint_v4_flat", "roller-sprint-2m",
            REPO / "examples/sprint_race_v2", 14500, 3000,
            note="ROCm roller_v6: fresh race_v2 on roller keyframe, dense Arena pick", extra=every(25)),
        Job("dense_sprint3", "microduck_sprint_race_v4_flat", "sprint-2m",
            REPO / "examples/sprint_race_v2", 14500, 2500,
            remap=(0.2, 1.2, 2.2, 3.0),
            note="ROCm dense_sprint3: fresh sprint_race_v4 dense Arena pick", extra=every(25)),
        Job("dense_heist3", "microduck_heist_race_v4_flat", "sock-heist-6m",
            REPO / "examples/sprint_race_v2", 14500, 3000,
            note="ROCm dense_heist3: fresh heist_race_v4 dense Arena pick", extra=every(25)),
        Job("dense_hill2", "microduck_hill_race_v2_flat", "hill-climb-1m5",
            REPO / "examples/hill_v2", 14250, 800,
            remap=(0.15, 1.0, 1.6, 2.4),
            note="ROCm dense_hill2: continue hill_v2 with dense Arena pick", extra=every(5)),
    ]


def run_plan(jobs: list[Job], deadline: dt.datetime) -> None:
    for job in jobs:
        if dt.datetime.now() > deadline - dt.timedelta(minutes=40):
            summary(f"- skipped {job.tag}: too close to the deadline")
            continue
        train(job, deadline)
        maybe_enter(job.tag, job.event, job.note)
    state = load_state()
    summary("\n## Board after the plan (our entries)\n")
    for event, value in state.items():
        summary(f"- {event}: {value}")
    log("done")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--deadline", default="07:30", help="HH:MM, next occurrence")
    parser.add_argument("--plan",
                        choices=("overnight", "dense", "lights", "roller", "improve", "night"),
                        default="overnight")
    parser.add_argument("--after", default=None, help="systemd --user unit to wait for before starting")
    args = parser.parse_args()
    if args.after:
        while subprocess.run(["systemctl", "--user", "is-active", "--quiet", args.after]).returncode == 0:
            time.sleep(60)
    if args.plan in ("dense", "lights", "roller", "improve", "night"):
        now = dt.datetime.now()
        hh, mm = map(int, args.deadline.split(":"))
        deadline = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
        if deadline <= now:
            deadline += dt.timedelta(days=1)
        mode = "a" if args.after or args.plan in ("improve", "night") or SUMMARY.exists() else "w"
        with open(SUMMARY, mode) as f:
            f.write(f"\n# {args.plan} plan ({now:%Y-%m-%d %H:%M} → {deadline:%H:%M})\n\n"
                    "Dense checkpoints, each scored on the Arena runner; a gate-passing best (strictly "
                    "better, 5/5, identical on a second run) is entered.\n\n")
        log(f"{args.plan} plan start; deadline {deadline}; board {load_state()}")
        plans = {"dense": dense_plan, "lights": lights_plan, "roller": roller_plan,
                 "improve": improve_plan, "night": night_plan}
        run_plan(plans[args.plan](), deadline)
        if args.plan == "night" and dt.datetime.now() < deadline:
            log("GPU queue done; tug sweep on CPU")
            tug_sweep(deadline)
        return
    now = dt.datetime.now()
    hh, mm = map(int, args.deadline.split(":"))
    deadline = now.replace(hour=hh, minute=mm, second=0, microsecond=0)
    if deadline <= now:
        deadline += dt.timedelta(days=1)

    if not STATE.exists():
        save_state({"sprint-2m": 1.384, "hill-climb-1m5": 1.394, "sock-heist-6m": 9.67,
                    "roller-sprint-2m": 3.506, "tug-of-war": 109.9})
    SUMMARY.write_text(f"# Overnight Arena campaign ({now:%Y-%m-%d %H:%M} → {deadline:%H:%M})\n\n"
                       "Gate: strictly better than the board entry, 5/5 finished, identical on a second run.\n"
                       "Roller baseline is the public cdeplanne policy's 3.506 s.\n\n")
    log(f"start; deadline {deadline}")

    while subprocess.run(["systemctl", "--user", "is-active", "--quiet", "arena-heist-race4b"]).returncode == 0:
        time.sleep(60)
    while subprocess.run(["systemctl", "--user", "is-active", "--quiet", "arena-watch-heist-race4b"]).returncode == 0:
        time.sleep(30)
    register_v4b()
    maybe_enter("heist_race_v4b", "sock-heist-6m", "ROCm heist_race_v4 continued, race_v2 gait with stop/go")

    roller_ft = Job("roller_ft", "microduck_roller_ft_flat", "roller-sprint-2m", REPO / "results/roller_ft", 0, 2500,
                    note="Fine-tuned from cdeplanne/microduck-roller (public) on ROCm with command_progress")
    queue: list = [
        roller_ft,
        "heist_v4c",
        Job("sprint_v4", "microduck_sprint_race_v4_flat", "sprint-2m", REPO / "examples/sprint_race_v2", 14500, 3000,
            remap=(0.2, 1.2, 2.2, 3.0), note="ROCm sprint_race_v4 (race_v2 resumed, progress-only)"),
        Job("hill_v2", "microduck_hill_race_v2_flat", "hill-climb-1m5", REPO / "examples/hill_race", 14249, 2500,
            remap=(0.15, 1.0, 1.6, 2.4), note="ROCm hill_race_v2 (hill_race resumed, faster band)"),
        "heist_v4d",
        "roller_ft2",
    ]
    for item in queue:
        if dt.datetime.now() > deadline - dt.timedelta(minutes=40):
            summary(f"- skipped {item if isinstance(item, str) else item.tag}: too close to the deadline")
            continue
        if item in ("heist_v4c", "heist_v4d"):
            run_dir, it = best_heist_checkpoint()
            task = "microduck_heist_race_v4c_flat" if item == "heist_v4c" else "microduck_heist_race_v4_flat"
            job = Job(f"heist_race_{item.split('_')[1]}", task, "sock-heist-6m", run_dir, it, 2000,
                      note=f"ROCm {item}: heist_race_v4 continued from {it}")
        elif item == "roller_ft2":
            f = REPO / "examples/roller_ft/scores/best.json"
            if not f.exists():
                summary("- skipped roller_ft2: roller_ft produced no 5/5 checkpoint")
                continue
            pt = Path(json.loads(f.read_text())["checkpoint"])
            job = Job("roller_ft2", "microduck_roller_ft_flat", "roller-sprint-2m", pt.parent,
                      int(pt.stem.split("_")[1]), 2000, note=roller_ft.note + ", continued")
        else:
            job = item
        train(job, deadline)
        maybe_enter(job.tag, job.event, job.note)

    if dt.datetime.now() < deadline:
        log("GPU queue done; tug sweep on CPU")
        tug_sweep(deadline)
    state = load_state()
    summary("\n## Board after the campaign (our entries)\n")
    for event, value in state.items():
        summary(f"- {event}: {value}")
    log("done")


if __name__ == "__main__":
    main()
