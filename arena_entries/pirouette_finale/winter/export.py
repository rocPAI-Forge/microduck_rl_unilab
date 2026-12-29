"""Export the ducks' meshes, every video frame's poses, the camera and the captions for scene.js.

    uv run --no-sync python arena_entries/pirouette_finale/winter/export.py <trace.npz>
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import mujoco
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE.parent), str(HERE.parents[2] / "scripts")]
import render_showcase as cut  # noqa: E402
from render_arena_trace import JOINT_NAMES, build_model  # noqa: E402

# Lower than the plain cut, so that the park and the sky are in the picture.
cut.CAMERA = [
    (0.0, 0.0, 0.0, 0.30, 2.75, 180.0, -5.5),
    (12.6, 0.0, 0.0, 0.30, 2.5, 180.0, -5.5),
    (14.0, 0.85, 0.0, 0.13, 0.86, 168.0, -5.0),
    (17.9, 0.83, 0.0, 0.12, 0.78, 205.0, -5.0),
    (19.8, 0.0, 0.0, 0.32, 3.0, 180.0, -5.0),
]

# The captions sit on the ice, clear of the tree and the sky.
HEAD, ROWS = cut.STYLE.split("Style: Title")[0], [
    ("Wish", "DejaVu Sans", 42, "&H00A8E4FF", 0, 44), ("Happy", "DejaVu Sans", 52, "&H00A8E4FF", 1, 96),
    ("HappyZh", "Noto Sans CJK SC", 34, "&H00FFFFFF", 6, 52), ("Link", "DejaVu Sans", 24, "&H00FFFFFF", 0, 18)]
cut.STYLE = HEAD + "".join(
    f"Style: {name},{font},{size},{colour},&H000000FF,&H40301808,&H80200C00,-1,0,0,0,100,100,{gap},0,1,2.5,1.5,2,40,40,{up},1\n"
    for name, font, size, colour, gap, up in ROWS) + "\n[Events]" + cut.STYLE.split("[Events]")[1]


def body_mesh(model: mujoco.MjModel, body: int) -> np.ndarray:
    """The body's visual triangles: position, normal and linear colour per corner."""
    parts = []
    for g in np.flatnonzero((model.geom_bodyid == body) & (model.geom_group == 2)):
        d = model.geom_dataid[g]
        v0, n0, f0, count = model.mesh_vertadr[d], model.mesh_normaladr[d], model.mesh_faceadr[d], model.mesh_facenum[d]
        rot = np.zeros(9)
        mujoco.mju_quat2Mat(rot, model.geom_quat[g])
        rot = rot.reshape(3, 3)
        pos = model.mesh_vert[v0 + model.mesh_face[f0 : f0 + count].ravel()] @ rot.T + model.geom_pos[g]
        nor = model.mesh_normal[n0 + model.mesh_facenormal[f0 : f0 + count].ravel()] @ rot.T
        mat = model.geom_matid[g]
        rgb = (model.mat_rgba[mat] if mat >= 0 else model.geom_rgba[g])[:3]
        parts.append(np.hstack([pos, nor, np.tile(rgb**2.2, (len(pos), 1))]))
    return np.vstack(parts).astype(np.float32)


def main() -> None:
    out = HERE / "data"
    out.mkdir(exist_ok=True)
    saved = np.load(sys.argv[1])
    dt, settle = float(saved["ctrl_dt"]), saved["settle"].shape[1]
    frames = np.concatenate((saved["settle"], saved["trace"]), axis=1).astype(np.float64)
    times = cut.performance_times(-settle * dt, (saved["trace"].shape[1] - 1) * dt, cut.GREETING_HOLD_S)
    model = build_model(1, 64, 64)
    data = mujoco.MjData(model)
    free = int(model.joint("duck0/trunk_base_freejoint").qposadr[0])
    joints = np.array([int(model.joint(f"duck0/{n}").qposadr[0]) for n in JOINT_NAMES])
    bodies = range(1, model.nbody)
    sizes = []
    with (out / "mesh.bin").open("wb") as file:
        for b in bodies:
            mesh = body_mesh(model, b)
            sizes.append(len(mesh))
            file.write(mesh.tobytes())
    poses = np.zeros((len(times), frames.shape[0], len(bodies), 7), dtype=np.float32)
    for i, t in enumerate(times):
        for k, pose in enumerate(cut.pose_at(frames, t / dt + settle)):
            data.qpos[free : free + 7], data.qpos[joints] = pose[:7], pose[7:]
            mujoco.mj_kinematics(model, data)
            poses[i, k] = np.hstack([data.xpos[1:], data.xquat[1:]])
    (out / "poses.bin").write_bytes(poses.tobytes())
    (out / "captions.ass").write_text(cut.subtitles(times, True))
    (out / "scene.json").write_text(json.dumps({
        "fps": cut.FPS, "frames": len(times), "ducks": frames.shape[0], "sizes": sizes, "times": times.tolist(),
        "camera": [cut.camera_at(t).tolist() for t in times]}))
    print(f"{len(times)} frames, {sum(sizes) // 3} triangles per duck")


if __name__ == "__main__":
    main()
