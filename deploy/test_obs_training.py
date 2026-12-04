"""Check that deploy/policy.py:build_obs equals the training observation (instanttrack.mdp.MDP.obs).

Random states of the G1 (q, dq, root orientation, angular velocity), previous actions and reference frames of a
LAFAN1 clip; the reference orientation is given to build_obs without heading alignment (training frame).

    uv run python deploy/test_obs_training.py
"""

import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import RobotState, build_obs, quat_to_mat  # noqa: E402

from instanttrack.dr import XiLayout
from instanttrack.kinematics import Kinematics
from instanttrack.mdp import MDP
from instanttrack.motion import MotionLib
from instanttrack.robot import get_robot
from instanttrack.rotations import mat_to_quat, quat_to_mat as t_quat_to_mat


def main():
    robot = get_robot("g1")
    kin = Kinematics(robot, "cpu")
    clip = sorted(os.listdir(robot.motion_dir))[0]
    motion = MotionLib([os.path.join(robot.motion_dir, clip)], kin, "cpu", robot.load_motion)
    mdp = MDP(kin, motion, torch.tensor(robot.default_joint_pos_list()), XiLayout(robot, "cpu").dim, robot.sensing)
    g = torch.Generator().manual_seed(0)
    N, J = 256, robot.num_joints
    quat = torch.randn(N, 4, generator=g)
    quat = quat / quat.norm(dim=-1, keepdim=True)
    R = t_quat_to_mat(quat)
    w = torch.randn(N, 3, generator=g)
    q, qd, a = torch.randn(N, J, generator=g), torch.randn(N, J, generator=g), torch.randn(N, J, generator=g)
    f = torch.randint(0, motion.num_frames, (N,), generator=g)
    S = (torch.zeros(N, 3), R, torch.zeros(N, 3), torch.einsum("nij,nj->ni", R, w), q, qd)  # world angular velocity
    xi = torch.zeros(N, mdp.xi_dim)
    o_train = mdp.obs(S, a, xi, f).numpy()
    q0 = np.array(robot.default_joint_pos_list())
    ref_q = mat_to_quat(motion.root_R[f]).numpy()
    err = 0.0
    for i in range(N):
        o = build_obs(RobotState(q[i].numpy(), qd[i].numpy(), quat[i].numpy(), w[i].numpy()), q0, a[i].numpy(), quat_to_mat(ref_q[i]))
        err = max(err, float(np.abs(o - o_train[i]).max()))
    print(f"{N} states: max |deploy obs - training obs| = {err:.2e}")
    sys.exit(0 if err < 1e-4 else 1)


if __name__ == "__main__":
    main()
