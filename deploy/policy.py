"""Robot-side policy loop of an exported InstantTrack policy (tools/export_onnx.py), with no InstantTrack code.

This is the reference implementation of what the C++ controller state
(unitree_rl_lab/.../State_InstantTrack.cpp) does on the robot, used by deploy/sim2sim.py and by the observation parity
test. Everything it needs comes from the ONNX file (network, baked reference motion, metadata) and from the robot's
low-level state: joint encoders (q, dq) and the pelvis IMU (quaternion wxyz, gyroscope in the IMU frame).

Observation (one step, instanttrack.mdp.MDP.obs; the policy normalizes it internally):
    q - q0 | dq | gyro (pelvis frame) | projected gravity | previous action | first two columns of R^T R_ref
R is the measured pelvis orientation and R_ref the reference pelvis orientation of the current frame, rotated about
z so that the reference's heading at the start frame equals the robot's heading when the policy takes over
(the robot's IMU yaw has an arbitrary zero). The policy reads the last ``observation_history`` steps, oldest first;
the history starts filled with copies of the first observation, as in training.

Joint order everywhere is the Unitree SDK motor order (G1 29-DoF: left leg, right leg, waist, left arm, right arm).
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np


# ---------------- rotations (wxyz quaternions, float64) ----------------
def quat_to_mat(q: np.ndarray) -> np.ndarray:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return np.array([
        [1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
        [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
        [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)],
    ])  # fmt: skip


def yaw_of(q: np.ndarray) -> float:
    w, x, y, z = np.asarray(q, dtype=np.float64) / np.linalg.norm(q)
    return float(np.arctan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z)))


def rot_z(yaw: float) -> np.ndarray:
    c, s = np.cos(yaw), np.sin(yaw)
    return np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]])


# ---------------- policy ----------------
class OnnxTrackingPolicy:
    """An exported policy: obs_history (1, H, O) + time_step (1, 1) -> actions and the baked reference."""

    def __init__(self, path: str, threads: int = 1):
        import onnxruntime as ort

        so = ort.SessionOptions()
        so.intra_op_num_threads = threads
        self.sess = ort.InferenceSession(path, so, providers=["CPUExecutionProvider"])
        self.meta = meta = self.sess.get_modelmeta().custom_metadata_map
        vec = lambda k: np.array(meta[k].split(","), dtype=np.float64)  # noqa: E731
        self.joint_names = meta["joint_names"].split(",")
        self.kp, self.kd = vec("joint_stiffness"), vec("joint_damping")
        self.q0, self.action_scale = vec("default_joint_pos"), vec("action_scale")
        self.q_lo = vec("joint_pos_lower") if "joint_pos_lower" in meta else None
        self.q_hi = vec("joint_pos_upper") if "joint_pos_upper" in meta else None
        self.H, self.dt = int(meta["observation_history"]), float(meta["control_dt"])
        self.num_frames = int(meta["motion_num_frames"])
        self.J = len(self.joint_names)
        self.O = int(self.sess.get_inputs()[0].shape[2])
        assert self.O == 3 * self.J + 12, f"observation size {self.O} != 3 J + 12"
        self.out_names = [o.name for o in self.sess.get_outputs()]

    def run(self, obs_history: np.ndarray, frame: int) -> dict[str, np.ndarray]:
        out = self.sess.run(None, {"obs_history": obs_history[None].astype(np.float32),
                                   "time_step": np.array([[float(frame)]], dtype=np.float32)})  # fmt: skip
        return {k: v[0] for k, v in zip(self.out_names, out)}

    def reference(self, frame: int) -> dict[str, np.ndarray]:
        """The baked reference at a frame (the reference outputs do not depend on the observation)."""
        return self.run(np.zeros((self.H, self.O), np.float32), frame)

    def targets(self, action: np.ndarray) -> np.ndarray:
        q = self.q0 + self.action_scale * action
        if self.q_lo is not None:
            q = np.clip(q, self.q_lo, self.q_hi)
        return q


@dataclass
class RobotState:
    q: np.ndarray  # (J,) joint positions, SDK order
    dq: np.ndarray  # (J,) joint velocities
    quat: np.ndarray  # (4,) pelvis IMU orientation, wxyz
    gyro: np.ndarray  # (3,) pelvis IMU angular velocity, IMU frame


def build_obs(s: RobotState, q0: np.ndarray, a_prev: np.ndarray, R_ref: np.ndarray) -> np.ndarray:
    """One observation step. R_ref: yaw-aligned reference pelvis orientation (3x3)."""
    R = quat_to_mat(s.quat)
    rel = R.T @ R_ref
    return np.concatenate((s.q - q0, s.dq, s.gyro, -R[2], a_prev, rel[:, :2].reshape(6))).astype(np.float32)


class TrackingController:
    """The policy phase of the controller state, called once per control step (50 Hz).

    ``start(state)`` when the policy takes over (the robot already stands in the reference's start pose), then
    ``step(state)`` returns the joint position targets for that step. ``done`` turns true after the last frame.
    """

    def __init__(self, policy: OnnxTrackingPolicy, frame_start: int = 0, frame_end: int | None = None):
        self.p = policy
        self.f0 = int(np.clip(frame_start, 0, policy.num_frames - 1))
        self.f1 = policy.num_frames - 1 if frame_end is None else int(np.clip(frame_end, self.f0, policy.num_frames - 1))
        self.done = False

    def start(self, s: RobotState):
        ref = self.p.reference(self.f0)
        q_ref0 = ref["body_quat_w"][0]
        # heading alignment: R_ref(robot world) = Rz(yaw_robot - yaw_ref(f0)) R_ref(motion world)
        self.align = rot_z(yaw_of(s.quat) - yaw_of(q_ref0))
        self.ref_quat = q_ref0  # reference pelvis orientation of the frame being observed
        self.a_prev = np.zeros(self.p.J)
        self.hist = None
        self.f = self.f0
        self.done = False
        self.last_obs = None

    def step(self, s: RobotState) -> np.ndarray:
        o = build_obs(s, self.p.q0, self.a_prev, self.align @ quat_to_mat(self.ref_quat))
        self.last_obs = o
        self.hist = np.repeat(o[None], self.p.H, 0) if self.hist is None else np.concatenate((self.hist[1:], o[None]))
        out = self.p.run(self.hist, self.f)
        a = out["actions"].astype(np.float64)
        if not np.all(np.isfinite(a)):
            raise FloatingPointError("non-finite action")
        self.a_prev, self.ref_quat = a, out["next_anchor_quat_w"]
        self.last_ref = out
        if self.f >= self.f1:
            self.done = True
        else:
            self.f += 1
        return self.p.targets(a)
