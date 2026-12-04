"""Sim-to-sim check of an exported policy in CPU MuJoCo, running the robot-side loop of deploy/policy.py.

The robot is simulated the way the hardware runs: explicit PD torques ``kp (q* - q) - kd dq`` computed at every
physics step (default 1 kHz, as in the motor drivers) and clipped at each motor's effort limit, joint targets updated
at 50 Hz by the policy, and observations from the joint encoders and the pelvis IMU only. Training used MuJoCo Warp
with implicit PD actuators at 5 ms; this script changes the integrator and the PD implementation on purpose.

Two robot models:
  --model training   the training scene (deploy/export_scene.py: same bodies, armature, contact, solver)
  --model unitree    Unitree's own G1 model of unitree_mujoco (scene_29dof.xml): independent masses, armature,
                     joint damping and friction loss, the model the DDS sim-to-sim test also uses

The sequence follows the controller on the robot (unitree_rl_lab FSM + State_InstantTrack):
  1. stand: --entry velocity (default): the robot stands in the default pose, as Unitree's walking policy (Velocity)
     leaves it; --entry fixstand: in Unitree's FixStand pose. A soft gantry holds it upright (it stands in for
     Velocity's balance, and for the real gantry; PD standing alone tips over);
  2. prelude (--prelude_s > 0 only): the joint targets move to the reference pose of the start frame, then hold;
  3. policy: the gantry is released, the policy gains are set and the policy tracks the motion to the end frame;
  failure = the training evaluator's termination (pelvis height error > 0.25 m or tilt error > 0.8 against the
  reference); abs_tilt_trip_s records when an absolute tilt check (--max_tilt) would have tripped.

Robustness options (all off by default): action latency, observation noise (training's noise widths x --noise),
motor gain errors, floor friction, link mass scale, random pushes.

    python deploy/sim2sim.py policy.onnx --model unitree --seconds 30 --video out.mp4 --json out.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from policy import OnnxTrackingPolicy, RobotState, TrackingController, quat_to_mat, rot_z, yaw_of  # noqa: E402

HERE = os.path.dirname(os.path.abspath(__file__))
# unitree_rl_lab deploy/robots/g1_29dof/config/config.yaml (upstream values)
FIXSTAND_Q = np.array([-0.1, 0, 0, 0.3, -0.2, 0, -0.1, 0, 0, 0.3, -0.2, 0, 0, 0, 0,
                       0, 0.25, 0, 0.97, 0.15, 0, 0, 0, -0.25, 0, 0.97, -0.15, 0, 0])  # fmt: skip
FIXSTAND_KP = np.array([100, 100, 100, 150, 40, 40, 100, 100, 100, 150, 40, 40, 200, 200, 200] + [40] * 14, float)
FIXSTAND_KD = np.array([2, 2, 2, 4, 2, 2, 2, 2, 2, 4, 2, 2, 5, 5, 5] + [10] * 14, float)
# training observation noise half-widths (instanttrack.sensing.SensingCfg)
NOISE = {"q": 0.01, "dq": 0.5, "gyro": 0.2, "gravity": 0.05}
TRACKED = ["pelvis", "left_hip_roll_link", "left_knee_link", "left_ankle_roll_link", "right_hip_roll_link",
           "right_knee_link", "right_ankle_roll_link", "torso_link", "left_shoulder_roll_link", "left_elbow_link",
           "left_wrist_yaw_link", "right_shoulder_roll_link", "right_elbow_link", "right_wrist_yaw_link"]  # fmt: skip


def find(names: list[str], name: str) -> int:
    hits = [i for i, n in enumerate(names) if n == name or n.endswith("/" + name)]
    assert len(hits) == 1, f"{name}: {hits}"
    return hits[0]


class SimRobot:
    def __init__(self, model: mujoco.MjModel, joint_names: list[str], effort: np.ndarray, sim_dt: float, rng,
                 implicit_pd: bool = False):
        self.m, self.rng = model, rng
        self.m.opt.timestep = sim_dt
        self.d = mujoco.MjData(model)
        jn = [model.joint(i).name for i in range(model.njnt)]
        self.jid = [find(jn, n) for n in joint_names]
        self.qadr = np.array([model.jnt_qposadr[j] for j in self.jid])
        self.vadr = np.array([model.jnt_dofadr[j] for j in self.jid])
        free = [i for i in range(model.njnt) if model.jnt_type[i] == mujoco.mjtJoint.mjJNT_FREE]
        assert len(free) == 1
        self.root_q, self.root_v = model.jnt_qposadr[free[0]], model.jnt_dofadr[free[0]]
        bn = [model.body(i).name for i in range(model.nbody)]
        self.pelvis = find(bn, "pelvis")
        self.tracked = [find(bn, b) for b in TRACKED]
        self.implicit = implicit_pd
        if implicit_pd:
            # the model's position actuators (training scene) integrate the PD implicitly, as in training
            an = [model.actuator(i).name for i in range(model.nu)]
            self.act = np.array([find(an, n) for n in joint_names])
            assert all(model.actuator_trnid[a, 0] == j for a, j in zip(self.act, self.jid)), "actuator / joint mismatch"
        else:
            # explicit PD replaces the model's actuators (position actuators of the training scene, motors of Unitree's)
            model.actuator_gainprm[:] = 0
            model.actuator_biasprm[:] = 0
        self.effort = effort
        self.kp_err = np.ones(len(joint_names))
        self.kd_err = np.ones(len(joint_names))
        self.support = None  # (pelvis position, yaw) the gantry holds, or None

    def hold(self):
        """Hold the pelvis at its current position and heading with a soft gantry (spring-damper wrench), as the
        robot hangs on a gantry while it stands up; released with ``self.support = None``."""
        self.support = (self.d.xpos[self.pelvis].copy(), yaw_of(self.d.qpos[self.root_q + 3 : self.root_q + 7]))

    def _gantry(self):
        self.d.xfrc_applied[self.pelvis] = 0
        if self.support is None:
            return
        p0, yaw0 = self.support
        v = self.d.qvel[self.root_v : self.root_v + 3]
        R = quat_to_mat(self.d.qpos[self.root_q + 3 : self.root_q + 7])
        w = R @ self.d.qvel[self.root_v + 3 : self.root_v + 6]
        Rd = rot_z(yaw0)
        E = Rd @ R.T  # orientation error, axis-angle approximation from the skew part
        e = 0.5 * np.array([E[2, 1] - E[1, 2], E[0, 2] - E[2, 0], E[1, 0] - E[0, 1]])
        dp = p0 - self.d.xpos[self.pelvis]
        dp[2] = max(0.0, dp[2] - 0.05)  # the rope only pulls up, and only once the pelvis sinks 5 cm below the start
        self.d.xfrc_applied[self.pelvis, :3] = 3000 * dp - 300 * v * np.array([1, 1, dp[2] > 0])
        self.d.xfrc_applied[self.pelvis, 3:] = 400 * e - 40 * w

    def place(self, q: np.ndarray, yaw: float = 0.0):
        mujoco.mj_resetData(self.m, self.d)
        self.d.qpos[self.qadr] = q
        self.d.qpos[self.root_q : self.root_q + 3] = (0, 0, 1.0)
        self.d.qpos[self.root_q + 3 : self.root_q + 7] = (np.cos(yaw / 2), 0, 0, np.sin(yaw / 2))
        mujoco.mj_forward(self.m, self.d)
        self.d.qpos[self.root_q + 2] -= self.lowest_point() - 0.001
        mujoco.mj_forward(self.m, self.d)

    def lowest_point(self) -> float:
        """Lowest point of the robot's collision geoms (corners of their local bounding boxes)."""
        signs = np.array([[i, j, k] for i in (-1, 1) for j in (-1, 1) for k in (-1, 1)], float)
        z = np.inf
        for g in range(self.m.ngeom):
            if self.m.geom_bodyid[g] == 0 or not (self.m.geom_contype[g] | self.m.geom_conaffinity[g]):
                continue
            if self.m.geom_type[g] in (mujoco.mjtGeom.mjGEOM_PLANE, mujoco.mjtGeom.mjGEOM_HFIELD):
                continue  # the ground (a body of its own in the training scene)
            c, h = self.m.geom_aabb[g, :3], self.m.geom_aabb[g, 3:]
            pts = self.d.geom_xpos[g] + (self.d.geom_xmat[g].reshape(3, 3) @ (c + signs * h).T).T
            z = min(z, pts[:, 2].min())
        return z

    def state(self) -> RobotState:
        q = self.d.qpos[self.root_q + 3 : self.root_q + 7].copy()
        w = self.d.qvel[self.root_v + 3 : self.root_v + 6].copy()  # free-joint angular velocity: pelvis frame
        return RobotState(self.d.qpos[self.qadr].copy(), self.d.qvel[self.vadr].copy(), q, w)

    def step(self, q_des: np.ndarray, kp: np.ndarray, kd: np.ndarray, n: int, push=None):
        if self.implicit:
            kpe, kde = kp * self.kp_err, kd * self.kd_err
            self.m.actuator_gainprm[self.act, 0] = kpe
            self.m.actuator_biasprm[self.act, 1] = -kpe
            self.m.actuator_biasprm[self.act, 2] = -kde
            self.d.ctrl[self.act] = q_des
        for _ in range(n):
            if not self.implicit:
                q, dq = self.d.qpos[self.qadr], self.d.qvel[self.vadr]
                tau = kp * self.kp_err * (q_des - q) - kd * self.kd_err * dq
                self.d.qfrc_applied[self.vadr] = np.clip(tau, -self.effort, self.effort)
            if push is not None:
                self.d.qvel[self.root_v : self.root_v + 3] += push
                push = None
            self._gantry()
            mujoco.mj_step(self.m, self.d)

    def tilt(self) -> float:
        R = quat_to_mat(self.d.qpos[self.root_q + 3 : self.root_q + 7])
        return float(np.arccos(np.clip(R[2, 2], -1, 1)))


def load_model(kind: str, path: str | None, unitree_dir: str) -> mujoco.MjModel:
    if kind == "training":
        return mujoco.MjModel.from_binary_path(path or os.path.join(HERE, "models", "g1_training.mjb"))
    return mujoco.MjModel.from_xml_path(path or os.path.join(unitree_dir, "unitree_robots", "g1", "scene_29dof.xml"))


def noisy(s: RobotState, scale: float, rng) -> RobotState:
    if scale <= 0:
        return s
    u = lambda n, w: (2 * rng.random(n) - 1) * w * scale  # noqa: E731
    axis = rng.normal(size=3)
    ang = np.linalg.norm(u(1, NOISE["gravity"]))
    axis = axis / np.linalg.norm(axis)
    dq = np.concatenate(([np.cos(ang / 2)], np.sin(ang / 2) * axis))  # small attitude error ~ gravity noise
    w, x, y, z = s.quat
    a, b, c, d = dq
    quat = np.array([w * a - x * b - y * c - z * d, w * b + x * a + y * d - z * c,
                     w * c - x * d + y * a + z * b, w * d + x * c - y * b + z * a])  # fmt: skip
    J = len(s.q)
    return RobotState(s.q + u(J, NOISE["q"]), s.dq + u(J, NOISE["dq"]), quat, s.gyro + u(3, NOISE["gyro"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx")
    ap.add_argument("--model", choices=["training", "unitree"], default="unitree")
    ap.add_argument("--model_path", default=None, help="override the model file")
    ap.add_argument("--unitree_mujoco", default=os.environ.get("UNITREE_MUJOCO", os.path.join(HERE, "..", "..", "upstream", "unitree_mujoco")))
    ap.add_argument("--start", type=float, default=0.0, help="start time in the motion (s)")
    ap.add_argument("--seconds", type=float, default=None, help="duration to track (default: to the end)")
    ap.add_argument("--sim_dt", type=float, default=0.001)
    ap.add_argument("--pd", choices=["explicit", "implicit"], default="explicit",
                    help="explicit: PD torques every physics step (motor drivers); implicit: the training scene's position "
                         "actuators (use with --model training --sim_dt 0.005 to reproduce training)")
    ap.add_argument("--stand_s", type=float, default=1.5)
    ap.add_argument("--entry", choices=["fixstand", "velocity"], default="velocity",
                    help="the state the motion is entered from (make_config.py: Velocity, as unitree_rl_lab's Mimic)")
    ap.add_argument("--prelude_s", type=float, default=0.0, help="blend to the start pose before the policy (0: none)")
    ap.add_argument("--hold_s", type=float, default=0.5)
    ap.add_argument("--latency_ms", type=float, default=0.0, help="delay from observation to applied joint targets")
    ap.add_argument("--noise", type=float, default=0.0, help="observation noise, x training's half-widths")
    ap.add_argument("--kp_scale", type=float, default=1.0, help="actual / commanded motor stiffness")
    ap.add_argument("--kd_scale", type=float, default=1.0)
    ap.add_argument("--gain_jitter", type=float, default=0.0, help="per-joint uniform +- relative gain error")
    ap.add_argument("--friction", type=float, default=1.0, help="scale of all geom sliding friction")
    ap.add_argument("--mass_scale", type=float, default=1.0, help="scale of every link mass and inertia")
    ap.add_argument("--push_every_s", type=float, default=0.0)
    ap.add_argument("--push_mps", type=float, default=0.5, help="horizontal root velocity kick")
    ap.add_argument("--no_clip_targets", action="store_true", help="do not clip joint targets at the joint limits")
    ap.add_argument("--max_tilt", type=float, default=1.0, help="absolute pelvis tilt (rad) at which abs_tilt_trip_s is recorded")
    ap.add_argument("--no_gantry", action="store_true", help="stand up without the gantry (PD standing alone tips over in simulation)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--video", default=None)
    ap.add_argument("--viewer", action="store_true", help="watch in the MuJoCo viewer, in real time (needs a display)")
    ap.add_argument("--json", default=None)
    a = ap.parse_args()
    rng = np.random.default_rng(a.seed)

    pol = OnnxTrackingPolicy(a.onnx)
    if a.no_clip_targets:
        pol.q_lo = pol.q_hi = None
    meta = pol.meta
    model = load_model(a.model, a.model_path, a.unitree_mujoco)
    if a.friction != 1.0:
        model.geom_friction[:, 0] *= a.friction
    if a.mass_scale != 1.0:
        model.body_mass[1:] *= a.mass_scale
        model.body_inertia[1:] *= a.mass_scale
    effort = np.array(meta["joint_effort_limit"].split(","), float) if "joint_effort_limit" in meta else np.full(pol.J, 1e3)
    robot = SimRobot(model, pol.joint_names, effort, a.sim_dt, rng, implicit_pd=a.pd == "implicit")
    robot.kp_err = a.kp_scale * (1 + a.gain_jitter * (2 * rng.random(pol.J) - 1))
    robot.kd_err = a.kd_scale * (1 + a.gain_jitter * (2 * rng.random(pol.J) - 1))
    n_sub = int(round(pol.dt / a.sim_dt))
    assert abs(n_sub * a.sim_dt - pol.dt) < 1e-9, "sim_dt must divide the control step"
    lat = int(round(a.latency_ms * 1e-3 / a.sim_dt))

    f0 = int(round(a.start / pol.dt))
    f1 = None if a.seconds is None else f0 + int(round(a.seconds / pol.dt))
    ctrl = TrackingController(pol, f0, f1)
    q_ref0 = pol.reference(ctrl.f0)["joint_pos"].astype(np.float64)

    renderer = frames = None
    if a.video:
        os.environ.setdefault("MUJOCO_GL", "egl")
        renderer = mujoco.Renderer(model, 480, 640)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation, cam.azimuth = 3.0, -12, 135
        frames = []

    viewer = None
    if a.viewer:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(model, robot.d)
    t_wall0 = time.perf_counter()

    def render():
        if viewer is not None:
            viewer.sync()
            lag = t_wall0 + t_sim - time.perf_counter()
            if lag > 0:
                time.sleep(lag)
        if renderer is not None and len(frames) * 1 / 30 <= t_sim:
            cam.lookat[:] = robot.d.xpos[robot.pelvis]
            renderer.update_scene(robot.d, cam)
            frames.append(renderer.render())

    # entry from FixStand: Unitree's stand pose; from Velocity: the walking policy stands in (about) the default pose
    q_stand = FIXSTAND_Q if a.entry == "fixstand" else pol.q0
    robot.place(q_stand, yaw=rng.uniform(-np.pi, np.pi))  # arbitrary heading: the controller must align
    if not a.no_gantry:
        robot.hold()  # from Velocity it stands in for the walking policy's balance until the motion starts
    t_sim, failed, why = 0.0, False, ""
    # 1-2. stand, prelude, hold (FixStand gains); no prelude when prelude_s = 0 (the policy starts from the pose)
    n_stand, n_pre, n_hold = (int(round(x / pol.dt)) for x in (a.stand_s, a.prelude_s, a.hold_s))
    if n_pre == 0:
        n_hold = 0
    for k in range(n_stand + n_pre + n_hold):
        s = max(0.0, min(1.0, (k - n_stand) / n_pre)) if n_pre > 0 else 0.0
        robot.step((1 - s) * q_stand + s * q_ref0, FIXSTAND_KP, FIXSTAND_KD, n_sub)
        t_sim += pol.dt
        render()
    if robot.tilt() > 1.0:
        failed, why = True, "fell before the policy started"
    robot.support = None  # gantry released when the policy takes over

    # 3. policy
    pending: list[tuple[int, np.ndarray]] = []  # (physics step when the targets apply, targets)
    q_des = robot.state().q
    errs_q, errs_body, tau_sat, steps = [], [], [], 0
    max_tilt, trip_at = 0.0, None
    xy0, travel = None, 0.0  # max horizontal pelvis distance from where the policy took over (floor space used)
    next_push = a.push_every_s if a.push_every_s > 0 else None
    t0_wall = time.perf_counter()
    first = True
    k_phys = 0
    while not failed and not ctrl.done:
        s = noisy(robot.state(), a.noise, rng)
        if first:
            ctrl.start(s)
            first = False
        tgt = ctrl.step(s)
        pending.append((k_phys + lat, tgt))
        ref = ctrl.last_ref
        # tracking errors of the frame just observed (its reference is ctrl.last_ref)
        st = robot.state()
        errs_q.append(np.sqrt(np.mean((st.q - ref["joint_pos"]) ** 2)))
        bp = robot.d.xpos[robot.tracked]
        R = quat_to_mat(st.quat)
        ref_bp, ref_root = ref["body_pos_w"], ref["body_pos_w"][0]
        dyaw = yaw_of(st.quat) - yaw_of(ref["body_quat_w"][0])
        anchor = np.array([bp[0, 0], bp[0, 1], ref_root[2]])
        ref_anch = anchor + (rot_z(dyaw) @ (ref_bp - ref_root).T).T  # as the training reward re-anchors
        errs_body.append(np.sqrt(np.mean(np.sum((ref_anch - bp) ** 2, -1))))
        del R
        push = None
        if next_push is not None and steps * pol.dt >= next_push:
            ang = rng.uniform(0, 2 * np.pi)
            push = np.array([np.cos(ang), np.sin(ang), 0.0]) * a.push_mps
            next_push += a.push_every_s
        for _ in range(n_sub):
            while pending and pending[0][0] <= k_phys:
                q_des = pending.pop(0)[1]
            robot.step(q_des, pol.kp, pol.kd, 1, push)
            push = None
            k_phys += 1
        q, dq = robot.d.qpos[robot.qadr], robot.d.qvel[robot.vadr]
        tau = pol.kp * (q_des - q) - pol.kd * dq
        tau_sat.append(float(np.mean(np.abs(tau) >= robot.effort * 0.999)))
        steps += 1
        t_sim += pol.dt
        render()
        # fall = the training evaluator's termination: pelvis height error > 0.25 m or tilt error (z-axis z component)
        # > 0.8 against the reference (instanttrack.mdp.RewardCfg); also record when an absolute tilt check would trip
        R_ref = quat_to_mat(ref["body_quat_w"][0])
        Rr = quat_to_mat(robot.d.qpos[robot.root_q + 3 : robot.root_q + 7])
        if xy0 is None:
            xy0 = robot.d.xpos[robot.pelvis][:2].copy()
        travel = max(travel, float(np.linalg.norm(robot.d.xpos[robot.pelvis][:2] - xy0)))
        tilt = robot.tilt()
        max_tilt = max(max_tilt, tilt)
        if trip_at is None and tilt > a.max_tilt:
            trip_at = steps * pol.dt
        if abs(R_ref[2, 2] - Rr[2, 2]) > 0.8:
            failed, why = True, f"tilt error at {steps * pol.dt:.2f} s of the policy"
        elif abs(ref["body_pos_w"][0][2] - robot.d.xpos[robot.pelvis][2]) > 0.25:
            failed, why = True, f"pelvis height error at {steps * pol.dt:.2f} s of the policy"

    res = {
        "onnx": os.path.basename(a.onnx), "motion": meta.get("motion"), "model": a.model,
        "start_s": f0 * pol.dt, "tracked_s": round(steps * pol.dt, 2),
        "target_s": round(((ctrl.f1 - ctrl.f0) + 1) * pol.dt, 2), "failed": failed, "why": why,
        "joint_rmse_deg": float(np.degrees(np.mean(errs_q))) if errs_q else None,
        "body_pos_err_cm": float(100 * np.mean(errs_body)) if errs_body else None,
        "travel_m": round(travel, 2),
        "max_tilt_deg": round(float(np.degrees(max_tilt)), 1),
        "abs_tilt_trip_s": trip_at,
        "torque_saturated_frac": float(np.mean(tau_sat)) if tau_sat else None,
        "realtime_factor": round(steps * pol.dt / max(1e-9, time.perf_counter() - t0_wall), 2),
        "settings": {k: v for k, v in vars(a).items() if k not in ("onnx", "video", "json", "unitree_mujoco", "model_path")},
    }
    print(json.dumps(res))
    if a.json:
        os.makedirs(os.path.dirname(os.path.abspath(a.json)), exist_ok=True)
        json.dump(res, open(a.json, "w"), indent=1)
    if frames:
        import imageio.v2 as imageio  # optional dependency for --video

        imageio.mimsave(a.video, frames, fps=30, macro_block_size=1)
    sys.exit(1 if failed else 0)


if __name__ == "__main__":
    main()
