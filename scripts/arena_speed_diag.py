"""Phase 0 Arena diagnostic: mean trunk forward speed of ONNX policies.

Uses microduck-arena's evaluate_at so physics matches the board. Compares our
entry against a downloaded top policy at a fixed commanded vx.

    cd ../microduck-arena && uv run python ../microduck_rl_unilab/scripts/arena_speed_diag.py \
      --ours ../microduck_rl_unilab/examples/sprint_race_v2/deploy/policy.onnx \
      --top ../microduck_rl_unilab/results/arena_diag/tops/sprint_quicksilver_v5.onnx \
      --event sprint-2m --vx 0.5
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from arena.constants import CTRL_DT
from arena.evaluate import evaluate_at
from arena.manifest import load_event
from arena.policy import load_policy


def _mean_vx(trace: np.ndarray) -> dict[str, float]:
    """trace: (frames, 3+4+14) trunk xyz + quat + joints."""
    if trace.ndim == 3:
        trace = trace[0]
    pos = np.asarray(trace[:, :3], dtype=np.float64)
    if len(pos) < 2:
        return {"mean_vx": 0.0, "peak_vx": 0.0, "mean_speed": 0.0, "distance_m": 0.0, "time_s": 0.0}
    dp = np.diff(pos, axis=0)
    vx = dp[:, 0] / CTRL_DT
    speed = np.linalg.norm(dp[:, :2], axis=1) / CTRL_DT
    return {
        "mean_vx": float(np.mean(vx)),
        "peak_vx": float(np.percentile(vx, 95)),
        "mean_speed": float(np.mean(speed)),
        "distance_m": float(pos[-1, 0] - pos[0, 0]),
        "time_s": float((len(pos) - 1) * CTRL_DT),
        "lateral_rms": float(np.sqrt(np.mean(np.square(pos[:, 1])))),
    }


def _probe(label: str, onnx: Path, event: str, vx: float) -> dict:
    manifest = load_event(event)
    policy = load_policy(onnx)
    result = evaluate_at(manifest, policy, vx)
    stats = _mean_vx(result.trace)
    row = {
        "label": label,
        "onnx": str(onnx),
        "event": event,
        "command_vx": vx,
        "score": float(result.score) if result.score is not None else None,
        "seeds_finished": result.seeds_finished,
        "per_seed": [
            {"seed": s.seed, "status": s.status, "time_s": s.time_s} for s in result.per_seed
        ],
        **stats,
    }
    return row


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--ours", type=Path, required=True)
    parser.add_argument("--top", type=Path, required=True)
    parser.add_argument("--event", default="sprint-2m")
    parser.add_argument("--vx", type=float, nargs="+", default=[0.5, 1.0, 1.2])
    parser.add_argument("--out", type=Path, default=None)
    args = parser.parse_args()

    rows = []
    for vx in args.vx:
        for label, path in (("ours", args.ours), ("top", args.top)):
            row = _probe(label, path, args.event, vx)
            rows.append(row)
            print(
                f"{label:4s} vx_cmd={vx:.2f}  finish={row['score']}  "
                f"mean_vx={row['mean_vx']:.3f}  peak95={row['peak_vx']:.3f}  "
                f"lat_rms={row['lateral_rms']:.3f}  seeds={row['seeds_finished']}/5"
            )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(rows, indent=2))
        print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
