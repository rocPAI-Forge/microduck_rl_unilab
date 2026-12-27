"""Write the "Pirouette soloist" Got a Talent timeline beside this file.

Eight ducks, 20 s. The front three play the entry's own ONNX (scripts/compose_onnx_moves.py:
the velstand_getup stand, DancePirouette360 and DancePirouette180, picked by the last body
command); the back five are borrowed from the Hub.

- 0, soloist, front centre: spins in pairs, about one full turn each, then three in a row for one more.
- 1-2, flanks: answer the soloist one after the other with DancePirouette180.
- 3-5, back, tumble: curled up until released, one wave and one tumble together in the finale.
- 6-7, back, sitstand: sit through the solo, stand up for the answers.

How far a spin turns depends on when it starts, so the ``SPINS`` times come from a search on
the Arena's seed-1 stage (the only one a performance plays) for a soloist who lands facing the
audience. Search with all eight ducks: a time found alone can end in a fall in the troupe. On
other seeds this soloist falls more often than not, so check again after any change. ``python make_timeline.py --local`` prints one local ONNX per duck for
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
    "self": EXAMPLES / "pirouette_troupe/deploy/policy.onnx",
    TUMBLE: EXAMPLES / "tumble/deploy/policy.onnx",
    SITSTAND: EXAMPLES / "sitstand/deploy/policy.onnx",
}
HOLD = [-1.0, 0.0, 0.0]
SIT = [1.0, 0.0, 0.0]
SPIN360, SPIN180 = 1.0, 2.0
BOW = [0.35, 0.35, 0.0, 0.0]
# (start, length) of every spin: soloist, left flank, right flank.
SPINS = {
    "solo": [(1.42, 1.14), (3.42, 1.36),
             (8.04, 1.18), (9.82, 1.28), (12.08, 1.32), (14.16, 1.52), (16.34, 1.44)],
    "left": [(5.28, 1.66), (9.92, 1.62), (15.44, 1.56)],
    "right": [(6.44, 1.58), (9.9, 1.46), (15.32, 1.66)],
}
WAVE, FINALE = (7.8, 8.2, 8.6), 17.2
FANFARE = [("C5", 18.0, 0.3), ("E5", 18.35, 0.3), ("G5", 18.7, 0.3), ("C6", 19.05, 0.8)]


def _keyframes(changes: list[tuple[float, dict]]) -> list[dict]:
    return [{"t": round(t, 2), **groups} for t, groups in sorted(changes, key=lambda c: c[0]) if t < DURATION]


def dancer(move: float, spins: list[tuple[float, float]], bows: list[tuple[float, float]]) -> list[dict]:
    """Stand; spin (wheee) in each `spins` window; bow in each `bows` window."""
    changes: list[tuple[float, dict]] = [(0.0, {})]
    for start, length in spins:
        changes += [(start, {"body": [0.0] * 5 + [move], "triggers": [0, 1]}), (start + length, {})]
    for start, end in bows:
        changes += [(start, {"head": BOW}), (end, {})]
    return _keyframes(changes)


def tumbler(wave: float) -> list[dict]:
    changes: list[tuple[float, dict]] = [(0.0, {"twist": HOLD})]
    for t in (wave, FINALE):
        changes += [(t, {"triggers": [0, 1]}), (t + 0.9, {"triggers": [1, 0]}), (t + 1.1, {})]
    changes.append((wave + 3.4, {"twist": HOLD}))
    return _keyframes(changes)


def sitter(up: float) -> list[dict]:
    return _keyframes([(0.0, {}), (0.1, {"twist": SIT}), (up, {"triggers": [1, 0]}), (up + 0.2, {}),
                       (11.5, {"twist": SIT}), (FINALE, {"triggers": [1, 0]}), (FINALE + 0.2, {})])


def duck(policy: str, x: float, y: float, pitch: float, keyframes: list[dict], **extra) -> dict:
    return {"policy": policy, "start": {"x": x, "y": y, "yaw": 0}, "voice": {"pitch": pitch}, **extra,
            "keyframes": keyframes}


def ducks(spins: dict = SPINS) -> list[dict]:
    song = [{"t": t, "note": n, "for": d, "vowel": "ah"} for n, t, d in FANFARE]
    return [
        duck("self", 0.5, 0.0, 0.6, dancer(SPIN360, spins["solo"], [(0.3, 1.0), (19.2, DURATION)]), song=song),
        duck("self", 0.25, -0.75, 0.75, dancer(SPIN180, spins["left"], [(19.2, DURATION)])),
        duck("self", 0.25, 0.75, 0.75, dancer(SPIN180, spins["right"], [(19.2, DURATION)])),
        duck(TUMBLE, -0.6, -1.35, 0.4, tumbler(WAVE[0])),
        duck(TUMBLE, -0.95, -0.2, 0.5, tumbler(WAVE[1])),
        duck(TUMBLE, -0.6, 1.1, 0.4, tumbler(WAVE[2])),
        duck(SITSTAND, -0.45, -0.45, 0.3, sitter(5.3)),
        duck(SITSTAND, -0.45, 0.55, 0.9, sitter(6.4)),
    ]


def timeline(spins: dict = SPINS) -> dict:
    return {"timeline_version": 2, "duration_s": DURATION, "ducks": ducks(spins)}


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
