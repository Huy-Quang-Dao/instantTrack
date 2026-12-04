"""Find the parts of motion clips that fit a small floor area, for deployment in a limited space.

A segment [t0, t0 + D] qualifies when the pelvis stays within ``--radius`` (horizontal) of where it starts, and it
starts in a calm, upright pose close to the default pose (low pelvis speed, small joint distance), so that the policy
can take over from Unitree's walking policy (Velocity) standing still. Qualifying segments are ranked by activity
(mean joint speed) and kept non-overlapping. The policy does not change: the controller plays the clip's ONNX from
``time_start`` to ``time_end`` (deploy/make_config.py ``clip.onnx@t0:t1``).

    python deploy/find_segments.py data/lafan1_b48/*.csv --radius 1.0 --min_s 15 --max_s 30 --top 2

Prints one line per segment and the make_config.py arguments.
"""

from __future__ import annotations

import argparse
import os

import numpy as np

# default joint pose of instanttrack.g1 (SDK order), the pose Velocity leaves the robot close to
Q0 = np.array([-0.312, 0, 0, 0.669, -0.363, 0, -0.312, 0, 0, 0.669, -0.363, 0, 0, 0, 0,
               0.2, 0.2, 0, 0.6, 0, 0, 0, 0.2, -0.2, 0, 0.6, 0, 0, 0])  # fmt: skip


def segments(path: str, fps: float, radius: float, min_s: float, max_s: float, step_s: float, max_start_q: float,
             max_start_v: float, top: int):
    raw = np.loadtxt(path, delimiter=",")
    p, q, z = raw[:, :2], raw[:, 7:36], raw[:, 2]
    x, y, w = raw[:, 3], raw[:, 4], raw[:, 6]  # root quaternion xyzw
    up = 1 - 2 * (x * x + y * y)  # z component of the pelvis z axis
    upright = (z >= 0.7) & (up >= np.cos(np.radians(15)))  # standing, as the robot is when the policy takes over
    T = len(raw)
    v = np.linalg.norm(np.gradient(p, 1 / fps, axis=0), axis=1)
    qd = np.abs(np.gradient(q, 1 / fps, axis=0)).mean(1)
    qdist = np.sqrt(((q - Q0) ** 2).mean(1))
    found = []
    for i0 in range(0, T - int(min_s * fps), int(step_s * fps)):
        if qdist[i0] > max_start_q or v[i0] > max_start_v or not upright[i0]:
            continue
        d = np.linalg.norm(p[i0:] - p[i0], axis=1)
        out = np.nonzero(d > radius)[0]
        n = (out[0] if len(out) else len(d)) - 1  # last frame inside the circle
        n = min(n, int(max_s * fps))
        if n < min_s * fps:
            continue
        # end in a calm moment too: the calmest frame of the last 3 s inside the circle
        lo = max(int(min_s * fps), n - int(3 * fps))
        i1 = i0 + lo + int(np.argmin(v[i0 + lo : i0 + n + 1]))
        found.append((float(qd[i0:i1].mean()), i0 / fps, i1 / fps, float(d[: i1 - i0].max())))
    found.sort(reverse=True)
    kept = []
    for act, t0, t1, dmax in found:
        if all(t1 <= a or t0 >= b for _, a, b, _ in kept):
            kept.append((act, t0, t1, dmax))
        if len(kept) == top:
            break
    return sorted(kept, key=lambda x: x[1])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("csv", nargs="+", help="motion files (LAFAN1 G1 CSV, 30 fps)")
    ap.add_argument("--fps", type=float, default=30.0)
    ap.add_argument("--radius", type=float, default=1.0, help="max horizontal pelvis distance from the start (m)")
    ap.add_argument("--min_s", type=float, default=15.0)
    ap.add_argument("--max_s", type=float, default=30.0)
    ap.add_argument("--step_s", type=float, default=0.5)
    ap.add_argument("--max_start_q", type=float, default=0.25, help="RMS joint distance from the default pose at the start (rad)")
    ap.add_argument("--max_start_v", type=float, default=0.3, help="pelvis speed at the start (m/s)")
    ap.add_argument("--top", type=int, default=2, help="segments per clip")
    ap.add_argument("--onnx_dir", default="config/policy/instanttrack", help="where make_config.py finds <clip>.onnx")
    a = ap.parse_args()
    args = []
    for f in a.csv:
        clip = os.path.splitext(os.path.basename(f))[0]
        for act, t0, t1, dmax in segments(f, a.fps, a.radius, a.min_s, a.max_s, a.step_s, a.max_start_q, a.max_start_v, a.top):
            print(f"{clip:24s} {t0:6.1f} - {t1:6.1f} s ({t1 - t0:4.1f} s)  pelvis within {dmax:.2f} m  activity {act:.2f} rad/s")
            args.append(f"{a.onnx_dir}/{clip}.onnx@{t0:.1f}:{t1:.1f}")
    print("\nmake_config.py arguments:\n" + " ".join(args))


if __name__ == "__main__":
    main()
