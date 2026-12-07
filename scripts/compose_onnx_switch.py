"""Merge two policies into one ONNX that switches on the forward-speed command.

``|obs[48]| < threshold`` (the Arena's zero command, e.g. a Sock Heist red light)
runs the ``--stand`` policy; anything else runs the ``--move`` policy. Both see
the same 61-D observation, so the result is still one 61-in, 14-out ONNX.

    uv run --no-sync scripts/compose_onnx_switch.py \
        --move examples/sprint_race_v4/deploy/policy.onnx \
        --stand examples/heist_v2/deploy/policy.onnx --output /tmp/heist_composite.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import compose, helper, numpy_helper

TWIST_X = 48
OBS_SIZE = 61


def _prefixed(path: Path, prefix: str) -> onnx.ModelProto:
    model = onnx.load(str(path))
    model = compose.add_prefix(model, prefix=prefix)
    (inp,) = model.graph.input
    for node in model.graph.node:
        node.input[:] = ["obs" if name == inp.name else name for name in node.input]
    return model


def compose_switch(move: Path, stand: Path, threshold: float) -> onnx.ModelProto:
    a = _prefixed(move, "move_")
    b = _prefixed(stand, "stand_")
    (a_out,) = a.graph.output
    (b_out,) = b.graph.output

    nodes = list(a.graph.node) + list(b.graph.node)
    inits = list(a.graph.initializer) + list(b.graph.initializer)
    inits += [
        numpy_helper.from_array(np.array([TWIST_X], dtype=np.int64), "switch_index"),
        numpy_helper.from_array(np.array(threshold, dtype=np.float32), "switch_threshold"),
    ]
    nodes += [
        helper.make_node("Gather", ["obs", "switch_index"], ["switch_cmd"], axis=1),
        helper.make_node("Abs", ["switch_cmd"], ["switch_cmd_abs"]),
        helper.make_node("Less", ["switch_cmd_abs", "switch_threshold"], ["switch_is_stop"]),
        helper.make_node("Where", ["switch_is_stop", b_out.name, a_out.name], ["actions"]),
    ]
    graph = helper.make_graph(
        nodes,
        "switch_on_twist_x",
        [helper.make_tensor_value_info("obs", onnx.TensorProto.FLOAT, [1, OBS_SIZE])],
        [helper.make_tensor_value_info("actions", onnx.TensorProto.FLOAT, [1, 14])],
        inits,
    )
    opset = max(
        max(o.version for o in a.opset_import if o.domain in ("", "ai.onnx")),
        max(o.version for o in b.opset_import if o.domain in ("", "ai.onnx")),
        13,
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = max(a.ir_version, b.ir_version)
    onnx.checker.check_model(model)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--move", type=Path, required=True)
    parser.add_argument("--stand", type=Path, required=True)
    parser.add_argument("--threshold", type=float, default=0.01)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model = compose_switch(args.move, args.stand, args.threshold)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))

    merged = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    move = ort.InferenceSession(str(args.move), providers=["CPUExecutionProvider"])
    stand = ort.InferenceSession(str(args.stand), providers=["CPUExecutionProvider"])
    obs = np.random.default_rng(0).normal(size=(1, OBS_SIZE)).astype(np.float32)
    obs[0, TWIST_X] = 0.8
    d_move = np.abs(merged.run(None, {"obs": obs})[0] - move.run(None, {move.get_inputs()[0].name: obs})[0]).max()
    obs[0, TWIST_X] = 0.0
    d_stand = np.abs(merged.run(None, {"obs": obs})[0] - stand.run(None, {stand.get_inputs()[0].name: obs})[0]).max()
    print(f"wrote {args.output}; move branch diff {d_move:.2e}, stand branch diff {d_stand:.2e}")


if __name__ == "__main__":
    main()
