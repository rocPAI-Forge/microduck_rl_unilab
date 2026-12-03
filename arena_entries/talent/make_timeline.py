"""Write the "Domino ducks" Got a Talent timelines beside this file.

The front five are the same in every version (the first duck is the entry
itself):

- 0-2 front row, tumble policy: `twist = [-1, 0, 0]` holds it curled up, and
  releasing to zeros sets off one sideways tumble about 0.2 s later.
- 3-4 flanks, roulade policy: rolls forward once, at the start.

The back three differ:

- ``original`` (timeline.json, the entry as first published): two sitstand
  ducks (`twist[0]` is the sit flag) and a sprint_stand walker (from standing
  it needs 0.3 m/s; 0.2 m/s does not start a step).
- ``bowling``: back row rewritten as a face-off. Middle sitstand faces the
  audience and sits/stands with the front-row waves (standing in for seated
  scoot, which sits on the Arena stage but does not scoot). Outer two face
  each other, hold still, then charge just before the finale freeze and
  knock each other over. A single Arena policy cannot both sprint and get
  up, so they stay down after the hit (heist walks; getup recovers but
  will not charge).
- ``statue``: two stop-and-go walkers that freeze on the waves (red light,
  green light) and a sprinter that bolts off the stage in the finale.
- ``clash``: same back-row idea as ``bowling`` (kept as a named alias of the
  face-off staging while previews still point at ``timeline_clash.json``).
- ``race``: a sitstand starter (sits for "ready", stands and quacks for "go")
  and two sprinters (sprint_race_straight and sprint_speed_1p68) racing off
  the stage.

A sprinter's path depends on the whole troupe (the shared physics, and how
its heading drifts while it stands), so the back-row starts were found by a
grid search on the Arena's seed-1 stage, the only seed a performance plays:
the front row tumbles as before, the pin falls and gets up, the walkers stay
behind the front row, and the sprinters leave the stage without touching
anyone.

Borrowed ducks name their Hub repo at a commit (``POLICIES``);
``python make_timeline.py --local <version>`` prints one local ONNX per duck
for scripts/arena_stage_preview.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DURATION = 20.0
HOLD = [-1.0, 0.0, 0.0]
SIT = [1.0, 0.0, 0.0]
DASH = [2.0, 0.0, 0.0]
WALK = [0.5, 0.0, 0.0]
POLICIES = {
    "tumble": "self",
    "roulade": "alexhegit/microduck-roulade@b64aeaf525ecd0f8cb5db3804590922bef4c4ba5",
    "sitstand": "alexhegit/microduck-sitstand@10b4b9ba0e5ca743066bd6f0ff43b655610e2612",
    "walker": "alexhegit/microduck-sprint-stand@14f9b31211c6aace1557d4598a14ca77bba823d8",
    "heist": "alexhegit/microduck-heist@5b1255af36b4ba97f7174460f000b1c8f8135f68",
    "getup": "self",
    "dash": "self",
    "dash_fast": "self",
}
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
LOCAL = {
    "tumble": EXAMPLES / "tumble/deploy/policy.onnx",
    "roulade": EXAMPLES / "roulade/deploy/policy.onnx",
    "sitstand": EXAMPLES / "sitstand/deploy/policy.onnx",
    "walker": EXAMPLES / "sprint_stand/deploy/policy.onnx",
    "heist": EXAMPLES / "heist/deploy/policy.onnx",
    "getup": EXAMPLES / "velstand_getup/deploy/policy.onnx",
    "dash": EXAMPLES / "sprint_race_straight/deploy_stage/policy.onnx",
    "dash_fast": EXAMPLES / "sprint_speed_1p68/deploy/policy.onnx",
}
# The front row's tumbles: first wave, reverse wave, finale.
WAVES = [(2.9, 5.0), (9.9, 12.0), (16.9, DURATION)]


def _keyframes(changes: list[tuple[float, dict]]) -> list[dict]:
    return [{"t": t, **groups} for t, groups in sorted(changes, key=lambda c: c[0])]


def tumbler(releases: list[float], holds: list[float]) -> list[dict]:
    """Hold at 0 and at each `holds` time; release (and wheee, then quack) at each `releases` time."""
    changes: list[tuple[float, dict]] = [(0.0, {"twist": HOLD})]
    for t in releases:
        changes += [(t, {"triggers": [0, 1]}), (t + 0.9, {"triggers": [1, 0]}), (t + 1.1, {})]
    changes += [(t, {"twist": HOLD}) for t in holds]
    return _keyframes(changes)


def roller() -> list[dict]:
    return _keyframes([(0.0, {"triggers": [0, 1]}), (1.0, {}), (1.6, {"triggers": [1, 0]}), (1.8, {})])


def sitter(sits: list[tuple[float, float]], bow: float | None = None, go_quack: bool = False) -> list[dict]:
    changes: list[tuple[float, dict]] = [(0.0, {})]
    for down, up in sits:
        changes += [(down, {"twist": SIT}), (up, {"triggers": [1, 0]} if go_quack else {})]
        if go_quack:
            changes.append((up + 0.2, {}))
    if bow is not None:
        changes += [(bow, {"twist": SIT}), (bow + 0.5, {"twist": SIT, "triggers": [1, 0]}),
                    (bow + 0.7, {"twist": SIT})]
    return _keyframes(changes)


def walker() -> list[dict]:
    return _keyframes([(0.0, {}), (2.0, {"twist": [0.3, 0.0, 0.0]}), (12.0, {})])


def stop_and_go(greens: list[tuple[float, float]]) -> list[dict]:
    """Walk on each green; stop dead (and quack) when it ends."""
    changes: list[tuple[float, dict]] = [(0.0, {})]
    for start, end in greens:
        changes += [(start, {"twist": WALK}), (end, {"triggers": [1, 0]}), (end + 0.2, {})]
    return _keyframes(changes)


def sprinter(go: float, wheee_s: float = 1.6) -> list[dict]:
    """Stand until `go`, then sprint (wheee while it lasts)."""
    return _keyframes([(0.0, {}), (go, {"twist": DASH, "triggers": [0, 1]}),
                       (go + wheee_s, {"twist": DASH})])


def charger(go: float, speed: float, hit: float) -> list[dict]:
    """Stand facing the other charger; at `go` walk at `speed` (wheee), quack on impact."""
    return _keyframes([(0.0, {}), (go, {"twist": [speed, 0.0, 0.0], "triggers": [0, 1]}),
                       (hit, {"triggers": [1, 0]}), (hit + 0.2, {})])


def pin(hit: float) -> list[dict]:
    """Stand; quack when knocked over."""
    return _keyframes([(0.0, {}), (hit, {"triggers": [1, 0]}), (hit + 0.2, {})])


def duck(policy: str, x: float, y: float, yaw: float, pitch: float, keyframes: list[dict], **extra) -> dict:
    return {"policy": POLICIES[policy], "start": {"x": x, "y": y, "yaw": yaw},
            "voice": {"pitch": pitch}, **extra, "keyframes": keyframes, "_local": policy}


def front() -> list[dict]:
    fanfare = [("C5", 18.0, 0.3), ("E5", 18.35, 0.3), ("G5", 18.7, 0.3), ("C6", 19.05, 0.8)]
    return [
        duck("tumble", -0.05, 0.0, 0, 0.55, tumbler([3.6, 10.6, 17.0], [6.6, 13.6]),
             song=[{"t": t, "note": n, "for": d, "vowel": "ah"} for n, t, d in fanfare]),
        duck("tumble", -0.05, -0.7, 0, 0.4, tumbler([3.0, 11.2, 17.0], [6.0, 14.2])),
        duck("tumble", -0.05, 0.7, 0, 0.7, tumbler([4.2, 10.0, 17.0], [7.2, 13.0])),
        duck("roulade", 0.0, -1.4, 0, 0.3, roller()),
        duck("roulade", 0.0, 1.4, 0, 0.8, roller()),
    ]


# Face-off chargers (bowling / clash). heist walks but does not get up;
# velstand_getup gets up but will not charge — Arena ducks keep one policy.
# Yaws/gap from a seed-1 grid search: at 90 / -90 they can drift past each
# other (~0.16 m); 90 / -95 with half_gap 1.0 meets at ~0.13 m and both fall.
CLASH = {"policy": "heist", "x": -0.95, "half_gap": 1.0, "go": 16.0, "speed": 1.0, "hit": 17.4,
         "yaws": (90, -95)}

# Middle sit windows: down while the front row is held curled, up for each wave.
# Mirrors WAVES holds/releases (holds ~6.0–6.6 / 13.0–14.2; releases ~3–4 / 10–11 / 17).
MIDDLE_SITS = [(0.1, 2.9), (6.0, 9.9), (13.0, 16.8)]

# Greens between the waves, with a freeze while the front row curls up again.
GREENS = [(1.0, 2.9), (5.0, 6.0), (7.4, 8.4), (12.0, 13.0)]


def back(version: str) -> list[dict]:
    if version == "original":
        return [
            duck("sitstand", -0.5, -0.5, 0, 0.35, sitter([(5.0, 8.5), (12.0, 15.0)], 18.0)),
            duck("sitstand", -0.5, 0.5, 0, 0.65, sitter([(5.6, 9.1), (12.6, 15.6)], 18.3)),
            duck("walker", -0.95, -1.5, 90, 0.5, walker()),
        ]
    if version in ("bowling", "clash"):
        return [
            duck("sitstand", -0.5, 0.0, 0, 0.5, sitter(MIDDLE_SITS)),
            duck(CLASH["policy"], CLASH["x"], -CLASH["half_gap"], CLASH["yaws"][0], 0.4,
                 charger(CLASH["go"], CLASH["speed"], CLASH["hit"])),
            duck(CLASH["policy"], CLASH["x"], CLASH["half_gap"], CLASH["yaws"][1], 0.75,
                 charger(CLASH["go"], CLASH["speed"], CLASH["hit"])),
        ]
    if version == "statue":
        return [
            duck("heist", -0.3, 1.6, -110, 0.6, stop_and_go(GREENS)),
            duck("heist", -0.6, 1.25, -110, 0.35, stop_and_go(GREENS)),
            duck("dash", -0.9, -1.5, 180, 0.9, sprinter(15.5)),
        ]
    if version == "race":
        return [
            duck("sitstand", -0.25, -1.6, 0, 0.45, sitter([(8.0, 10.4)], go_quack=True)),
            duck("dash", -0.9, -1.6, 40, 0.85, sprinter(10.6)),
            duck("dash_fast", -0.55, -1.6, 25, 0.25, sprinter(10.6)),
        ]
    raise ValueError(version)


VERSIONS = ("original", "bowling", "statue", "race", "clash")


def timeline(version: str) -> dict:
    ducks = [{k: v for k, v in d.items() if k != "_local"} for d in front() + back(version)]
    return {"timeline_version": 2, "duration_s": DURATION, "ducks": ducks}


def local_policies(version: str) -> list[str]:
    return [str(LOCAL[d["_local"]]) for d in front() + back(version)]


def path_of(version: str) -> Path:
    name = "timeline.json" if version == "original" else f"timeline_{version}.json"
    return Path(__file__).with_name(name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--local", choices=VERSIONS, help="print one local ONNX per duck and exit")
    args = parser.parse_args()
    if args.local:
        print(" ".join(local_policies(args.local)))
    else:
        for version in VERSIONS:
            path_of(version).write_text(json.dumps(timeline(version), indent=1) + "\n")
            print(f"wrote {path_of(version)}")
