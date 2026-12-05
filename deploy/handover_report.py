"""Peaks at the hand-overs into and out of a motion, from deploy/sim_dds.py --log traces.

sim_dds.py records every 20 ms: time, pelvis height, tilt, the largest joint speed and the largest torque command /
motor effort limit over the window, and the commanded stiffness of the left hip pitch, which tells the controller
states apart (the motion state uses the policy's gains, `--policy_kp`). For each trace: the peaks over 1.5 s after
the policy takes over (entry) and after it hands over (exit), and the largest tilt over the next 4.5 s.

    python deploy/handover_report.py runs/*.json
"""

from __future__ import annotations

import argparse
import json

import numpy as np


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("traces", nargs="+")
    ap.add_argument("--policy_kp", type=float, default=40.18, help="left hip pitch stiffness of the policy")
    a = ap.parse_args()
    print("| trace | fell (s) | entry torque / limit | entry joint speed (rad/s) | exit torque / limit | exit joint speed | "
          "exit tilt (rad) | tilt next 4.5 s |")
    print("|---|---|---|---|---|---|---|---|")
    for f in a.traces:
        d = json.load(open(f))
        t, z, tilt, dq, tau, kp = np.array(d["trace"]).T
        idx = np.nonzero(np.abs(kp - a.policy_kp) < 0.5)[0]
        if len(idx) == 0:
            print(f"| {f} | no motion state |")
            continue
        i_in, i_out = idx[0], min(idx[-1] + 1, len(t) - 1)

        def peak(i):
            w = (t >= t[i] - 0.1) & (t <= t[i] + 1.5)
            return tau[w].max(), dq[w].max(), tilt[w].max()

        (ti, di, _), (to, do, so) = peak(i_in), peak(i_out)
        after = (t > t[i_out] + 1.5) & (t <= t[i_out] + 6)
        nxt = tilt[after].max() if after.any() else float("nan")
        fell = "-" if d["fell_at"] is None else f"{d['fell_at']:.1f}"
        print(f"| {f.split('/')[-1]} | {fell} | {ti:.2f} | {di:.1f} | {to:.2f} | {do:.1f} | {so:.2f} | {nxt:.2f} |")


if __name__ == "__main__":
    main()
