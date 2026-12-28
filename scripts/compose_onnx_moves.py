"""Merge a standing policy and one-shot moves into one ONNX, picked by the last command slot.

``obs[60]`` (the sixth body command, which none of these policies uses) selects who acts:
0 is ``--stand`` with the command as given, k is the k-th ``--move`` with the whole command
zeroed, as it was trained. ``--steered`` policies are numbered after the moves and get the command
as given (a walk needs its velocity). An Arena stage duck keeps one policy, so this is how it can wait,
spin on a beat and stand again.

    uv run --no-sync scripts/compose_onnx_moves.py --stand examples/velstand_getup/deploy/policy.onnx \
        --move spin360.onnx spin180.onnx --output /tmp/moves.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import compose, helper, numpy_helper

OBS_SIZE = 61
COMMAND = slice(48, 61)
SELECT = 60


def compose_moves(stand: Path, moves: list[Path], steered: list[Path] = ()) -> onnx.ModelProto:
    zeroed, moves = len(moves), [*moves, *steered]
    mask = np.ones((1, OBS_SIZE), dtype=np.float32)
    mask[0, COMMAND] = 0.0
    no_select = np.ones((1, OBS_SIZE), dtype=np.float32)
    no_select[0, SELECT] = 0.0
    inits = [
        numpy_helper.from_array(mask, "no_command"),
        numpy_helper.from_array(no_select, "no_select"),
        numpy_helper.from_array(np.array([SELECT], dtype=np.int64), "select_index"),
    ]
    nodes = [
        helper.make_node("Mul", ["obs", "no_command"], ["obs_move"]),
        helper.make_node("Mul", ["obs", "no_select"], ["obs_stand"]),
        helper.make_node("Gather", ["obs", "select_index"], ["select"], axis=1),
    ]
    opsets, ir, outputs = [13], [], []
    for k, path in enumerate([stand, *moves]):
        model = compose.add_prefix(onnx.load(str(path)), prefix=f"p{k}_")
        (inp,), (out,) = model.graph.input, model.graph.output
        source = "obs_move" if 1 <= k <= zeroed else "obs_stand"
        for node in model.graph.node:
            node.input[:] = [source if name == inp.name else name for name in node.input]
        nodes += model.graph.node
        inits += model.graph.initializer
        outputs.append(out.name)
        opsets += [o.version for o in model.opset_import if o.domain in ("", "ai.onnx")]
        ir.append(model.ir_version)
    current = outputs[0]
    for k, name in enumerate(outputs[1:], start=1):
        inits.append(numpy_helper.from_array(np.array(k - 0.5, dtype=np.float32), f"from_{k}"))
        chosen = "actions" if k == len(moves) else f"chosen_{k}"
        nodes += [
            helper.make_node("Greater", ["select", f"from_{k}"], [f"is_{k}"]),
            helper.make_node("Where", [f"is_{k}", name, current], [chosen]),
        ]
        current = chosen
    graph = helper.make_graph(
        nodes, "moves_on_last_command",
        [helper.make_tensor_value_info("obs", onnx.TensorProto.FLOAT, [1, OBS_SIZE])],
        [helper.make_tensor_value_info("actions", onnx.TensorProto.FLOAT, [1, 14])], inits,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", max(opsets))])
    model.ir_version = max(ir)
    onnx.checker.check_model(model)
    return model


def max_difference(merged: Path, stand: Path, moves: list[Path], steered: list[Path] = ()) -> float:
    """The largest action difference between the merged ONNX and each source, on random observations."""
    session = ort.InferenceSession(str(merged), providers=["CPUExecutionProvider"])
    rng, worst = np.random.default_rng(0), 0.0
    for k, path in enumerate([stand, *moves, *steered]):
        source = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        for _ in range(50):
            obs = rng.normal(size=(1, OBS_SIZE)).astype(np.float32)
            alone = obs.copy()
            alone[0, COMMAND if 1 <= k <= len(moves) else SELECT] = 0.0
            obs[0, SELECT] = k
            got = session.run(None, {"obs": obs})[0]
            want = source.run(None, {source.get_inputs()[0].name: alone})[0]
            worst = max(worst, float(np.abs(got - want).max()))
    return worst


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--stand", type=Path, required=True)
    parser.add_argument("--move", type=Path, nargs="+", required=True)
    parser.add_argument("--steered", type=Path, nargs="*", default=[], help="policies that keep the command")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(compose_moves(args.stand, args.move, args.steered), str(args.output))
    worst = max_difference(args.output, args.stand, args.move, args.steered)
    print(f"wrote {args.output}; largest difference from the sources {worst:.2e}")
    if worst > 1e-4:
        raise SystemExit("the merged policy does not match its sources")


if __name__ == "__main__":
    main()
