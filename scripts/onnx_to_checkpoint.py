"""Turn an exported 61-512-256-128-14 policy ONNX back into an rsl_rl checkpoint.

The actor (MLP and observation normalizer) comes from the ONNX; the critic, its
normalizer and the optimizer state come from a template checkpoint of the same
architecture (the loader requires one). Used to fine-tune a public Arena
policy whose training checkpoint is not published (credit its author).

    uv run --no-sync scripts/onnx_to_checkpoint.py public.onnx \
        --template examples/sprint_race_v2/model_14500.pt --output /tmp/run/model_0.pt
"""

from __future__ import annotations

import argparse
from pathlib import Path

import onnx
import torch
from onnx import numpy_helper

LAYERS = ("mlp.0", "mlp.2", "mlp.4", "mlp.6")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("onnx", type=Path)
    parser.add_argument("--template", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--iter", type=int, default=0)
    parser.add_argument("--action-std", type=float, default=0.3)
    parser.add_argument("--eps", type=float, default=0.01, help="rsl_rl EmpiricalNormalization eps")
    args = parser.parse_args()

    model = onnx.load(str(args.onnx))
    weights = {i.name: torch.from_numpy(numpy_helper.to_array(i).copy()) for i in model.graph.initializer}
    sub = next(n for n in model.graph.node if n.op_type == "Sub")
    div = next(n for n in model.graph.node if n.op_type == "Div")
    # The ONNX divides by its final denominator; rsl_rl's normalizer divides by std + eps.
    # Keep std = denominator and fold (std + eps) / std into the first layer's input columns.
    mean, std = weights[sub.input[1]], weights[div.input[1]]
    weights["mlp.0.weight"] = weights["mlp.0.weight"] * ((std + args.eps) / std).reshape(1, -1)

    ckpt = torch.load(args.template, map_location="cpu", weights_only=False)
    actor = ckpt["actor_state_dict"]
    for layer in LAYERS:
        for part in ("weight", "bias"):
            src = weights[f"{layer}.{part}"]
            if actor[f"{layer}.{part}"].shape != src.shape:
                raise SystemExit(f"{layer}.{part}: {tuple(src.shape)} vs template {tuple(actor[f'{layer}.{part}'].shape)}")
            actor[f"{layer}.{part}"] = src.clone()
    actor["obs_normalizer._mean"] = mean.reshape(1, -1).clone()
    actor["obs_normalizer._std"] = std.reshape(1, -1).clone()
    actor["obs_normalizer._var"] = std.reshape(1, -1).square()
    actor["distribution.std_param"] = torch.full_like(actor["distribution.std_param"], args.action_std)
    ckpt["iter"] = args.iter
    args.output.parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.output)
    print(f"wrote {args.output} (actor from {args.onnx.name}, critic from {args.template.name})")


if __name__ == "__main__":
    main()
