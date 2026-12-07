"""Wrap a policy ONNX so it never answers a non-finite or out-of-range target.

Observations are cleaned (NaN -> 0, clipped to ``--obs-clip``) before the policy and
actions after it (NaN -> 0, clipped to ``--action-clip`` rad around the default
pose). In a Tug of War rating a fallen duck whose policy answered NaN or a huge
target lost the bout as a fault (-200 cm); clean, it is an ordinary loss.

    uv run --no-sync scripts/onnx_sanitize.py in.onnx --output out.onnx
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
from onnx import helper, numpy_helper


def _clean(nodes: list, inits: list, src: str, dst: str, bound: float, tag: str) -> None:
    inits += [
        numpy_helper.from_array(np.array(0.0, dtype=np.float32), f"{tag}_zero"),
        numpy_helper.from_array(np.array(-bound, dtype=np.float32), f"{tag}_lo"),
        numpy_helper.from_array(np.array(bound, dtype=np.float32), f"{tag}_hi"),
    ]
    nodes += [
        helper.make_node("IsNaN", [src], [f"{tag}_isnan"]),
        helper.make_node("Where", [f"{tag}_isnan", f"{tag}_zero", src], [f"{tag}_nonan"]),
        helper.make_node("Clip", [f"{tag}_nonan", f"{tag}_lo", f"{tag}_hi"], [dst]),
    ]


def sanitize(model: onnx.ModelProto, obs_clip: float, action_clip: float) -> onnx.ModelProto:
    graph = model.graph
    (inp,) = graph.input
    (out,) = graph.output
    raw_in, clean_in = inp.name, f"{inp.name}_clean"
    raw_out = f"{out.name}_raw"
    for node in graph.node:
        node.input[:] = [clean_in if name == raw_in else name for name in node.input]
        node.output[:] = [raw_out if name == out.name else name for name in node.output]
    pre, post, inits = [], [], []
    _clean(pre, inits, raw_in, clean_in, obs_clip, "sanitize_obs")
    _clean(post, inits, raw_out, out.name, action_clip, "sanitize_act")
    nodes = pre + list(graph.node) + post
    del graph.node[:]
    graph.node.extend(nodes)
    graph.initializer.extend(inits)
    onnx.checker.check_model(model)
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("onnx", type=Path)
    parser.add_argument("--obs-clip", type=float, default=100.0)
    parser.add_argument("--action-clip", type=float, default=1.5)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()

    model = sanitize(onnx.load(str(args.onnx)), args.obs_clip, args.action_clip)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    onnx.save(model, str(args.output))

    before = ort.InferenceSession(str(args.onnx), providers=["CPUExecutionProvider"])
    after = ort.InferenceSession(str(args.output), providers=["CPUExecutionProvider"])
    obs = np.random.default_rng(0).normal(size=(1, 61)).astype(np.float32) * 0.1
    a = before.run(None, {before.get_inputs()[0].name: obs})[0]
    b = after.run(None, {after.get_inputs()[0].name: obs})[0]
    bad = obs.copy()
    bad[0, 20] = np.nan
    c = after.run(None, {after.get_inputs()[0].name: bad})[0]
    print(f"wrote {args.output}; in-range diff {np.abs(np.clip(a, -args.action_clip, args.action_clip) - b).max():.2e}, "
          f"NaN obs -> finite actions: {bool(np.isfinite(c).all())}")


if __name__ == "__main__":
    main()
