"""Write the Got a Talent timeline of "The Last Pirouette" beside this file.

Eight ducks, 20 s. The front three play one ONNX (scripts/compose_onnx_moves.py: the
velstand_getup stand, then 1 DancePirouette360, 2 roulade, 3 the sprint_stand walk, picked by the
last body command); the back five are borrowed from the Hub.

- 0-4 s: the front three walk on from upstage and stop in a V.
- 4-7 s: they look left and right and nod to the audience.
- 7-13 s: left, right, then the soloist roll forward, each with a tumble behind them.
- 14 s on: the only pirouette, one full turn together. The policy is not released afterwards: it
  settles in a low lunge, head up, and that is the closing pose. The back row stays down for it.

One 360 on the Arena's XL330 model turns about 200 degrees, so the turn is two starts joined by a
short stand. ``ROLLS`` and ``TURNS`` come from a search on seed 1, the only one a performance plays;
check again after any change. ``python make_timeline.py --local`` prints one local ONNX per duck for
scripts/arena_stage_preview.py.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

DURATION = 20.0
EXAMPLES = Path(__file__).resolve().parents[2] / "examples"
TUMBLE = "alexhegit/microduck-domino-ducks@47d4c5336ddc87d9ae218b88cbe597c6b5831b1d"
SITSTAND = "alexhegit/microduck-sitstand@10b4b9ba0e5ca743066bd6f0ff43b655610e2612"
LOCAL = {
    "self": EXAMPLES / "pirouette_finale/deploy/policy.onnx",
    TUMBLE: EXAMPLES / "tumble/deploy/policy.onnx",
    SITSTAND: EXAMPLES / "sitstand/deploy/policy.onnx",
}
SPIN360, ROLL, WALK = 1.0, 2.0, 3.0
HOLD = [-1.0, 0.0, 0.0]
SIT = [1.0, 0.0, 0.0]
NOD = [0.35, 0.35, 0.0, 0.0]
FRONT = ("solo", "left", "right")
# (speed, seconds) of the walk on.
WALKS = {"solo": (0.3, 1.9), "left": (0.3, 1.4), "right": (0.3, 1.4)}
# (start, length) of the forward roll.
ROLLS = {"left": (7.22, 1.44), "right": (8.98, 1.12), "solo": (10.56, 1.74)}
# (first start, its length, second start): the second runs to the end.
TURNS = {"solo": (14.18, 0.78, 15.7), "left": (14.14, 1.0, 15.76), "right": (14.14, 1.06, 15.82)}
FANFARE = [("C5", 14.2, 0.3), ("E5", 14.6, 0.3), ("G5", 15.0, 0.3), ("C6", 18.4, 1.2)]


def _keyframes(changes: list[tuple[float, dict]]) -> list[dict]:
    return [{"t": round(t, 2), **groups} for t, groups in sorted(changes, key=lambda c: c[0]) if t < DURATION]


def _move(k: float, **groups) -> dict:
    return {"body": [0.0] * 5 + [k], **groups}


def dancer(who: str, rolls: dict, turns: dict) -> list[dict]:
    speed, seconds = WALKS[who]
    roll, roll_s = rolls[who]
    first, first_s, second = turns[who]
    side = -1.0 if who == "left" else 1.0
    return _keyframes([
        (0.0, {}), (0.6, _move(WALK, twist=[speed, 0.0, 0.0])), (0.6 + seconds, _move(WALK)), (1.2 + seconds, {}),
        (4.2, {"head": [0.0, 0.0, 0.6 * side, 0.0]}), (4.9, {"head": [0.0, 0.0, -0.6 * side, 0.0]}), (5.6, {}),
        (6.0, {"head": NOD, "triggers": [1, 0]}), (6.5, {}),
        (roll, _move(ROLL, triggers=[0, 1])), (roll + roll_s, {}),
        (first, _move(SPIN360, triggers=[0, 1])), (first + first_s, {}), (second, _move(SPIN360)),
    ])


def tumbler(go: float) -> list[dict]:
    """Curled up, one tumble at `go`, then curled up again for the finale."""
    return _keyframes([(0.0, {"twist": HOLD}), (go, {"triggers": [0, 1]}), (go + 1.1, {}), (go + 3.0, {"twist": HOLD})])


def sitter(up: float) -> list[dict]:
    return _keyframes([(0.0, {}), (0.1, {"twist": SIT}), (up, {"triggers": [1, 0]}), (up + 0.2, {}),
                       (13.2, {"twist": SIT})])


def duck(policy: str, x: float, y: float, pitch: float, keyframes: list[dict], **extra) -> dict:
    return {"policy": policy, "start": {"x": x, "y": y, "yaw": 0}, "voice": {"pitch": pitch}, **extra,
            "keyframes": keyframes}


def ducks(rolls: dict = ROLLS, turns: dict = TURNS) -> list[dict]:
    song = [{"t": t, "note": n, "for": d, "vowel": "ah"} for n, t, d in FANFARE]
    return [
        duck("self", -0.2, 0.0, 0.6, dancer("solo", rolls, turns), song=song),
        duck("self", -0.32, -0.85, 0.75, dancer("left", rolls, turns)),
        duck("self", -0.32, 0.85, 0.75, dancer("right", rolls, turns)),
        duck(TUMBLE, -0.65, -1.4, 0.4, tumbler(7.4)),
        duck(TUMBLE, -0.95, -0.2, 0.5, tumbler(10.6)),
        duck(TUMBLE, -0.65, 1.1, 0.4, tumbler(8.9)),
        duck(SITSTAND, -0.55, -0.5, 0.3, sitter(4.2)),
        duck(SITSTAND, -0.55, 0.55, 0.9, sitter(4.9)),
    ]


def timeline(rolls: dict = ROLLS, turns: dict = TURNS) -> dict:
    return {"timeline_version": 2, "duration_s": DURATION, "ducks": ducks(rolls, turns)}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--local", action="store_true", help="print one local ONNX per duck and exit")
    args = parser.parse_args()
    if args.local:
        print(" ".join(str(LOCAL[d["policy"]]) for d in ducks()))
    else:
        path = Path(__file__).with_name("timeline.json")
        path.write_text(json.dumps(timeline(), indent=1) + "\n")
        print(f"wrote {path}")
