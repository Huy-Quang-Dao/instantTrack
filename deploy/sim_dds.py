"""DDS sim-to-sim: a simulated G1 that speaks the robot's low-level DDS interface, for the real controller binary.

The simulator publishes ``rt/lowstate`` (unitree_hg LowState_: joint encoders, pelvis IMU, wireless remote) at
500 Hz and applies the latest ``rt/lowcmd`` (unitree_hg LowCmd_) as the motor drivers do: PD torque
``tau + kp (q - q_m) + kd (dq - dq_m)`` at every physics step (1 kHz), clipped at the motor's effort limit. The
controller (unitree_rl_lab g1_ctrl with State_InstantTrack) runs unchanged against it with ``--network lo``; on the
robot it runs with the robot's network interface instead.

Unitree's own G1 model (unitree_mujoco scene_29dof.xml) is the default; ``--model training`` uses the training scene.
The remote can be scripted (``--remote``) so that a full run needs no gamepad, e.g.
    --remote "2:LT+up:0.3, 6:LT+up:2.2"   # t=2 s L2+up (FixStand); t=6 s hold L2 2 s + up (motion 1)
A soft gantry holds the pelvis while the robot stands up and is released at ``--release_s`` seconds, or with
``--release_s -1`` when the controller switches to the policy's gains (the policy takes over), as on the robot.

    # terminal 1                                     # terminal 2
    python deploy/sim_dds.py --remote "..." --release_s 10.5     ./g1_ctrl --network lo
"""

from __future__ import annotations

import argparse
import json
import os
import struct
import sys
import threading
import time

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sim2sim import SimRobot, load_model  # noqa: E402

from unitree_sdk2py.core.channel import ChannelFactoryInitialize, ChannelPublisher, ChannelSubscriber  # noqa: E402
from unitree_sdk2py.idl.default import unitree_hg_msg_dds__LowState_  # noqa: E402
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_, LowState_  # noqa: E402

G1_JOINTS = ["left_hip_pitch_joint", "left_hip_roll_joint", "left_hip_yaw_joint", "left_knee_joint",
             "left_ankle_pitch_joint", "left_ankle_roll_joint", "right_hip_pitch_joint", "right_hip_roll_joint",
             "right_hip_yaw_joint", "right_knee_joint", "right_ankle_pitch_joint", "right_ankle_roll_joint",
             "waist_yaw_joint", "waist_roll_joint", "waist_pitch_joint", "left_shoulder_pitch_joint",
             "left_shoulder_roll_joint", "left_shoulder_yaw_joint", "left_elbow_joint", "left_wrist_roll_joint",
             "left_wrist_pitch_joint", "left_wrist_yaw_joint", "right_shoulder_pitch_joint",
             "right_shoulder_roll_joint", "right_shoulder_yaw_joint", "right_elbow_joint", "right_wrist_roll_joint",
             "right_wrist_pitch_joint", "right_wrist_yaw_joint"]  # fmt: skip
# wireless_remote bytes 2-3 (Unitree remote layout, as unitree_mujoco writes them)
BTN = {"RB": (2, 0), "LB": (2, 1), "START": (2, 2), "SELECT": (2, 3), "RT": (2, 4), "LT": (2, 5),
       "A": (3, 0), "B": (3, 1), "X": (3, 2), "Y": (3, 3), "up": (3, 4), "right": (3, 5), "down": (3, 6), "left": (3, 7)}  # fmt: skip


def effort_limits(model: mujoco.MjModel, robot: SimRobot) -> np.ndarray:
    """Per-motor torque limit of the model: the joint's actuatorfrcrange, else its actuator's forcerange."""
    lim = []
    for j in robot.jid:
        if model.jnt_actfrclimited[j]:
            lim.append(model.jnt_actfrcrange[j, 1])
        else:
            acts = [i for i in range(model.nu) if model.actuator_trnid[i, 0] == j]
            assert acts and model.actuator_forcelimited[acts[0]], f"no torque limit for joint {model.joint(j).name}"
            lim.append(model.actuator_forcerange[acts[0], 1])
    return np.array(lim, float)


def parse_remote(spec: str):
    """'t:BTN+BTN:dur, ...' -> [(t0, t1, [buttons])]; 'LT+up' with a long duration holds both."""
    events = []
    for item in filter(None, (x.strip() for x in spec.split(","))):
        t, btns, dur = item.split(":")
        events.append((float(t), float(t) + float(dur), btns.split("+")))
    return events


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", choices=["training", "unitree"], default="unitree")
    ap.add_argument("--model_path", default=None)
    ap.add_argument("--unitree_mujoco", default=os.environ.get("UNITREE_MUJOCO", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "upstream", "unitree_mujoco")))
    ap.add_argument("--network", default="lo")
    ap.add_argument("--domain", type=int, default=0)
    ap.add_argument("--sim_dt", type=float, default=0.001)
    ap.add_argument("--state_hz", type=float, default=500.0)
    ap.add_argument("--remote", default="", help="scripted remote presses 't:BTN+BTN:dur, ...'")
    ap.add_argument("--release_s", type=float, default=0.0, help="release the gantry at this time; -1: when the policy's gains appear; 0: no gantry")
    ap.add_argument("--duration", type=float, default=60.0)
    ap.add_argument("--log", default=None, help="write a JSON summary (pelvis height / tilt over time, falls)")
    ap.add_argument("--video", default=None)
    ap.add_argument("--viewer", action="store_true", help="open the MuJoCo viewer (needs a display)")
    a = ap.parse_args()

    ChannelFactoryInitialize(a.domain, a.network)
    model = load_model(a.model, a.model_path, a.unitree_mujoco)
    robot = SimRobot(model, G1_JOINTS, np.full(29, np.inf), a.sim_dt, np.random.default_rng(0))
    robot.effort = effort = effort_limits(model, robot)
    robot.place(np.zeros(29))  # zero pose, as the robot hangs before FixStand
    if a.release_s != 0:
        robot.hold()
    lock = threading.Lock()
    cmd = {"q": np.zeros(29), "dq": np.zeros(29), "kp": np.zeros(29), "kd": np.zeros(29), "tau": np.zeros(29), "t": -1.0}

    def on_cmd(msg: LowCmd_):
        with lock:
            for i in range(29):
                m = msg.motor_cmd[i]
                cmd["q"][i], cmd["dq"][i], cmd["kp"][i], cmd["kd"][i], cmd["tau"][i] = m.q, m.dq, m.kp, m.kd, m.tau
            cmd["t"] = time.monotonic()

    sub = ChannelSubscriber("rt/lowcmd", LowCmd_)
    sub.Init(on_cmd, 10)
    pub = ChannelPublisher("rt/lowstate", LowState_)
    pub.Init()
    st = unitree_hg_msg_dds__LowState_()
    st.mode_machine = 0  # simulation
    events = parse_remote(a.remote)
    renderer, frames = None, []
    if a.video:
        os.environ.setdefault("MUJOCO_GL", "egl")
        renderer = mujoco.Renderer(model, 480, 640)
        cam = mujoco.MjvCamera()
        cam.distance, cam.elevation, cam.azimuth = 3.0, -12, 135
    viewer = None
    if a.viewer:
        from mujoco import viewer as mj_viewer

        viewer = mj_viewer.launch_passive(model, robot.d)
    trace, fell_at = [], None
    peak_dq, peak_tau = 0.0, 0.0  # over each 20 ms trace window: largest joint speed, largest torque / effort limit
    n_state = int(round(1.0 / a.state_hz / a.sim_dt))
    t_start = time.monotonic()
    k = 0
    print(f"sim_dds: {a.model} model on {a.network} (domain {a.domain}), {a.duration:.0f} s", flush=True)
    while k * a.sim_dt < a.duration:
        t = k * a.sim_dt
        with lock:
            c = {x: v.copy() for x, v in cmd.items() if x != "t"}
        # gantry: released at --release_s, or (--release_s -1) when the controller switches to the policy's gains
        # (left hip pitch stiffness between Passive's 0 and FixStand's 100)
        if robot.support is not None and ((a.release_s > 0 and t >= a.release_s) or (a.release_s < 0 and 0 < c["kp"][0] < 90)):
            robot.support = None
            print(f"sim_dds: gantry released at {t:.2f} s", flush=True)
        q, dq = robot.d.qpos[robot.qadr], robot.d.qvel[robot.vadr]
        tau = c["tau"] + c["kp"] * (c["q"] - q) + c["kd"] * (c["dq"] - dq)
        robot.d.qfrc_applied[robot.vadr] = np.clip(tau, -effort, effort)
        peak_dq = max(peak_dq, float(np.abs(dq).max()))
        peak_tau = max(peak_tau, float((np.abs(tau) / effort).max()))
        robot._gantry()
        mujoco.mj_step(robot.m, robot.d)
        if k % n_state == 0:
            s = robot.state()
            for i in range(29):
                st.motor_state[i].q, st.motor_state[i].dq = float(s.q[i]), float(s.dq[i])
                st.motor_state[i].tau_est = float(robot.d.qfrc_applied[robot.vadr[i]])
            st.imu_state.quaternion = [float(x) for x in s.quat]
            st.imu_state.gyroscope = [float(x) for x in s.gyro]
            remote = bytearray(40)
            for t0, t1, btns in events:
                if t0 <= t < t1:
                    for b in btns:
                        byte, bit = BTN[b]
                        remote[byte] |= 1 << bit
            st.wireless_remote = list(remote)
            pub.Write(st)
        if k % 20 == 0:
            z, tilt = float(robot.d.xpos[robot.pelvis][2]), robot.tilt()
            # t, pelvis height, tilt, peak joint speed (rad/s), peak torque / effort limit, left hip pitch kp (phase)
            trace.append((round(t, 3), round(z, 4), round(tilt, 4), round(peak_dq, 2), round(peak_tau, 3), round(float(c["kp"][0]), 1)))
            peak_dq, peak_tau = 0.0, 0.0
            if fell_at is None and robot.support is None and (tilt > 1.0 or z < 0.35) and t > 1.0:
                fell_at = t
                print(f"sim_dds: robot fell at {t:.2f} s", flush=True)
            if renderer is not None and k % 33 == 0:
                cam.lookat[:] = robot.d.xpos[robot.pelvis]
                renderer.update_scene(robot.d, cam)
                frames.append(renderer.render())
        if viewer is not None and k % 20 == 0:
            if not viewer.is_running():
                break
            viewer.sync()
        k += 1
        lag = t_start + k * a.sim_dt - time.monotonic()  # real time: the controller runs on the wall clock
        if lag > 0:
            time.sleep(lag)
    res = {"model": a.model, "duration": a.duration, "fell_at": fell_at, "release_s": a.release_s, "trace": trace}
    print(json.dumps({k: v for k, v in res.items() if k != "trace"}), flush=True)
    if a.log:
        json.dump(res, open(a.log, "w"))
    if frames:
        import imageio.v2 as imageio

        imageio.mimsave(a.video, frames, fps=30, macro_block_size=1)


if __name__ == "__main__":
    main()
