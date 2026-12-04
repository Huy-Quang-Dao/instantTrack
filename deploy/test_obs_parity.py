"""Check that the C++ observation of the robot controller (InstantTrackObs.h) equals deploy/policy.py:build_obs.

Random robot states, actions, reference orientations and heading alignments (500 cases, 29 joints) are fed to both;
the test fails above 1e-5 (float32 rounding).

    python deploy/test_obs_parity.py <build dir of g1_29dof>/instanttrack_obs_test
"""

import subprocess
import sys

import numpy as np

sys.path.insert(0, __file__.rsplit("/", 1)[0])
from policy import RobotState, build_obs, quat_to_mat, rot_z  # noqa: E402


def rand_quat(rng):
    q = rng.normal(size=4)
    return q / np.linalg.norm(q)


def main():
    exe = sys.argv[1]
    rng = np.random.default_rng(0)
    J, cases, ref = 29, [], []
    for _ in range(500):
        q, dq, q0, a = rng.normal(size=J), 5 * rng.normal(size=J), 0.3 * rng.normal(size=J), rng.normal(size=J)
        quat, gyro, rq, yaw = rand_quat(rng), rng.normal(size=3), rand_quat(rng), rng.uniform(-np.pi, np.pi)
        cases.append(" ".join(str(x) for x in [J, *q, *dq, *q0, *quat, *gyro, *a, *rq, yaw]))
        ref.append(build_obs(RobotState(q, dq, quat, gyro), q0, a, rot_z(yaw) @ quat_to_mat(rq)))
    out = subprocess.run([exe], input="\n".join(cases) + "\n", capture_output=True, text=True, check=True).stdout
    cpp = np.array([[float(x) for x in line.split()] for line in out.strip().split("\n")])
    err = np.abs(cpp - np.array(ref)).max()
    print(f"{len(cases)} cases, observation size {cpp.shape[1]}: max |C++ - Python| = {err:.2e}")
    sys.exit(0 if err < 1e-5 else 1)


if __name__ == "__main__":
    main()
