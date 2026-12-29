"""Render the showcase cut of "The Last Pirouette": moving camera, slow motion and captions.

Wide and in real time until the pirouette; then the camera comes down in front of the soloist, the
turn plays in slow motion while the camera drifts round it, and the shot pulls back to the whole
stage for the closing pose. Motion between control steps is interpolated; nothing else is changed.
``--greeting`` swaps the captions for a New Year wish and ends on the project link.

    MUJOCO_GL=egl uv run --no-sync python arena_entries/pirouette_finale/render_showcase.py \
        <trace.npz from scripts/arena_stage_preview.py> --video showcase.mp4
"""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path

import mujoco
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "scripts"))
from render_arena_trace import JOINT_NAMES, build_model  # noqa: E402

FFMPEG = "/usr/bin/ffmpeg" if Path("/usr/bin/ffmpeg").exists() else "ffmpeg"
FPS, WIDTH, HEIGHT = 50, 1280, 720
HOLD_S = 1.8  # the last frame, held
# (performance time, playback speed), linear in between.
SPEED = [(0.0, 1.0), (13.7, 1.0), (14.1, 0.4), (15.0, 0.4), (15.15, 0.8), (15.6, 0.8), (15.75, 0.4),
         (17.6, 0.4), (18.0, 1.0), (20.0, 1.0)]
# (performance time, look-at x y z, distance, azimuth, elevation), eased in between.
CAMERA = [
    (0.0, 0.0, 0.0, 0.12, 2.7, 180.0, -16.0),
    (12.6, 0.0, 0.0, 0.12, 2.7, 180.0, -16.0),
    (14.0, 0.85, 0.0, 0.10, 0.80, 168.0, -5.0),
    (17.9, 0.83, 0.0, 0.09, 0.72, 205.0, -5.0),
    (19.7, 0.0, 0.0, 0.12, 2.7, 180.0, -16.0),
]
# (from, to, text) in performance time.
CAPTIONS = [
    (0.0, 3.3, "Three Microducks take the stage"),
    (3.6, 6.5, "A look around, and a nod to the crowd"),
    (6.9, 12.6, "Forward rolls, one after another"),
    (13.3, 17.8, "Saved for last: one 360°"),
    (18.2, 99.0, "All together. Hold the pose."),
]
SLOW = (14.0, 17.8)
LINK = "github.com/rocPAI-Forge/microduck_rl_unilab"
GREETING_HOLD_S = 4.5  # long enough to read the link
# (from, to, style, text) in performance time.
GREETING = [
    (0.3, 6.5, "Wish", "Three little ducks have a wish for you"),
    (6.9, 12.6, "Wish", "Rolling out of 2026…"),
    (13.3, 17.8, "Wish", "…spinning into 2027!"),
    (18.6, 99.0, "Happy", "Happy New Year 2027"),
    (18.6, 99.0, "HappyZh", "新年快乐"),
    (19.6, 99.0, "Link", LINK),
]
STYLE = """[Script Info]
ScriptType: v4.00+
PlayResX: 1280
PlayResY: 720

[V4+ Styles]
Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, Shadow, Alignment, MarginL, MarginR, MarginV, Encoding
Style: Title,DejaVu Sans,50,&H0000CCFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,1,0,1,2,0,8,40,40,28,1
Style: Caption,DejaVu Sans,36,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,0,0,0,0,100,100,0,0,1,2,0,8,40,40,100,1
Style: Slow,DejaVu Sans,24,&H0000CCFF,&H000000FF,&H00303030,&H00000000,0,0,0,0,100,100,0,0,1,2,0,1,24,24,18,1
Style: Note,DejaVu Sans,22,&H00FFFFFF,&H000000FF,&H00303030,&H00000000,0,0,0,0,100,100,0,0,1,2,0,3,24,24,18,1
Style: Wish,DejaVu Sans,46,&H0000CCFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,0,0,1,2,0,8,40,40,44,1
Style: Happy,DejaVu Sans,62,&H0000CCFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,1,0,1,2,0,8,40,40,22,1
Style: HappyZh,Noto Sans CJK SC,52,&H00FFFFFF,&H000000FF,&H00000000,&H00000000,-1,0,0,0,100,100,6,0,1,2,0,8,40,40,100,1
Style: Link,DejaVu Sans,34,&H00FFFFFF,&H000000FF,&H00202020,&H00000000,-1,0,0,0,100,100,0,0,1,3,0,2,40,40,46,1

[Events]
Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text
"""


def performance_times(start: float, end: float, hold: float) -> np.ndarray:
    """The performance time shown by each video frame."""
    knots, speeds = np.array(SPEED).T
    times = [start]
    while times[-1] < end:
        times.append(times[-1] + float(np.interp(times[-1], knots, speeds)) / FPS)
    times[-1] = end
    return np.array(times + [end] * round(hold * FPS))


def camera_at(t: float) -> np.ndarray:
    for a, b in zip(CAMERA, CAMERA[1:]):
        if t <= b[0]:
            u = float(np.clip((t - a[0]) / (b[0] - a[0]), 0.0, 1.0))
            u = u * u * (3.0 - 2.0 * u)
            return np.array(a[1:]) * (1.0 - u) + np.array(b[1:]) * u
    return np.array(CAMERA[-1][1:])


def pose_at(frames: np.ndarray, index: float) -> np.ndarray:
    """Every duck's trunk pose and joints at a fractional control step."""
    i = min(int(index), frames.shape[1] - 1)
    a, b, u = frames[:, i], frames[:, min(i + 1, frames.shape[1] - 1)].copy(), index - i
    b[:, 3:7] *= np.where((a[:, 3:7] * b[:, 3:7]).sum(1, keepdims=True) < 0.0, -1.0, 1.0)
    out = a * (1.0 - u) + b * u
    out[:, 3:7] /= np.linalg.norm(out[:, 3:7], axis=1, keepdims=True)
    return out


def subtitles(times: np.ndarray, greeting: bool) -> str:
    def stamp(t: float) -> str:
        s = min(float(np.searchsorted(times, t)), len(times)) / FPS
        return f"{int(s // 3600)}:{int(s // 60) % 60:02d}:{s % 60:05.2f}"

    def line(style: str, a: float, b: float, text: str) -> str:
        return f"Dialogue: 0,{stamp(a)},{stamp(b)},{style},,0,0,0,,{text}\n"

    if greeting:
        return STYLE + "".join(line(style, a, b, "{\\fad(300,200)}" + text) for a, b, style, text in GREETING)
    return STYLE + line("Title", -9.0, 99.0, "The Last Pirouette") + line(
        "Note", -9.0, 99.0, "MuJoCo simulation · reinforcement-learned policies"
    ) + line("Slow", *SLOW, "{\\fad(200,200)}Slow motion") + "".join(
        line("Caption", a, b, "{\\fad(200,200)}" + text) for a, b, text in CAPTIONS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("trace", type=Path)
    parser.add_argument("--video", type=Path, required=True)
    parser.add_argument("--greeting", action="store_true", help="the New Year cut")
    args = parser.parse_args()
    saved = np.load(args.trace)
    dt, settle = float(saved["ctrl_dt"]), saved["settle"].shape[1]
    frames = np.concatenate((saved["settle"], saved["trace"]), axis=1).astype(np.float64)
    times = performance_times(-settle * dt, (saved["trace"].shape[1] - 1) * dt,
                              GREETING_HOLD_S if args.greeting else HOLD_S)
    captions = args.video.resolve().with_suffix(".ass")
    captions.write_text(subtitles(times, args.greeting))

    model = build_model(frames.shape[0], WIDTH, HEIGHT)
    model.vis.quality.offsamples = 8
    model.vis.map.znear = 0.005
    data = mujoco.MjData(model)
    where = [(int(model.joint(f"duck{k}/trunk_base_freejoint").qposadr[0]),
              np.array([int(model.joint(f"duck{k}/{n}").qposadr[0]) for n in JOINT_NAMES]))
             for k in range(frames.shape[0])]
    renderer = mujoco.Renderer(model, height=HEIGHT, width=WIDTH)
    camera = mujoco.MjvCamera()
    camera.type = mujoco.mjtCamera.mjCAMERA_FREE
    ffmpeg = subprocess.Popen(
        [FFMPEG, "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{WIDTH}x{HEIGHT}",
         "-r", str(FPS), "-i", "-", "-vf", f"ass={captions.name}", "-c:v", "libx264", "-preset", "slow",
         "-crf", "18", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(args.video.resolve())],
        stdin=subprocess.PIPE, cwd=captions.parent)
    assert ffmpeg.stdin is not None
    for t in times:
        pose = pose_at(frames, t / dt + settle)
        for k, (free, joints) in enumerate(where):
            data.qpos[free : free + 7] = pose[k, :7]
            data.qpos[joints] = pose[k, 7:]
        mujoco.mj_forward(model, data)
        x, y, z, camera.distance, camera.azimuth, camera.elevation = camera_at(t)
        camera.lookat[:] = (x, y, z)
        renderer.update_scene(data, camera)
        ffmpeg.stdin.write(renderer.render().tobytes())
    ffmpeg.stdin.close()
    if ffmpeg.wait():
        raise SystemExit("ffmpeg failed")
    renderer.close()
    captions.unlink()
    print(f"wrote {args.video}: {len(times) / FPS:.1f} s; slow motion from "
          f"{np.searchsorted(times, SLOW[0]) / FPS:.1f} to {np.searchsorted(times, SLOW[1]) / FPS:.1f} s")


if __name__ == "__main__":
    main()
