"""Unitree G1 for real-robot deployment: the g1 robot (same model, joints, gains, action scale and default pose) with
joint friction and the domain randomization that a policy needs to transfer to the hardware.

Measured in deploy/sim2sim.py: a policy trained on ``g1`` tracks dance1_subject1 on the training model but falls
after 21 s on Unitree's own G1 model (unitree_mujoco), and only because of the joint damping and friction loss that
the training model lacks; Unitree's model is also 1.8 kg heavier (35.1 vs 33.3 kg).

Nominal joint friction: Unitree's actuator model of the G1 motors (unitree_rl_lab,
``assets/robots/unitree_actuators.py``: ``tau -= Fs tanh(qd / Va) + Fd qd``), as MuJoCo friction loss (Fs, N m) and
joint damping (Fd, N m s/rad), with Unitree's motor assignment (``UNITREE_G1_29DOF_CFG``):

    N7520-14.3  hip pitch, hip yaw, waist yaw                            Fs 1.6  Fd 0.16
    N7520-22.5  hip roll, knee                                           Fs 2.4  Fd 0.24
    N5020-16    shoulders, elbows, wrist roll, ankles, waist roll/pitch  Fs 0.6  Fd 0.06
    W4010-25    wrist pitch, wrist yaw                                   Fs 0.6  Fd 0.06

Self-collisions are on (g1 turns them off), between box proxies of the arms, the trunk and thighs, and the shins
and feet (see _self_collision_boxes): in Unitree's model a g1_real policy without them falls on most clips
(arms against the torso, hands against the thighs, knees together), and survives all of them once self-collisions
are switched off there; the blinkReactor and public LAFAN1 references themselves interpenetrate in 3-5 % of frames.

Domain randomization, on top of g1's terms (floor friction, encoder offsets, torso CoM offset), per episode:
- friction loss and joint damping x0.5-2 of the nominal values, per joint;
- rotor armature x0.4-1.2 per joint (Unitree's model: 0.01 for every motor);
- torso mass x0.9-1.5 with a CoM shift (Unitree's model: 9.6 kg against the URDF's 6.8 kg);
- the other link masses x0.95-1.15 (pseudo-inertia; massless sensor frames excluded);
- motor stiffness / damping x0.9-1.1 per joint (commanded vs actual gains);
- command delay 0-20 ms (mjlab actuator delay, 0-4 physics steps; the world model then also sees a_{t-1});
- pushes: root velocity kicks (0.5 m/s horizontal, 0.2 m/s vertical, 0.52/0.52/0.78 rad/s) every 1-3 s (BeyondMimic).

Observation noise is g1's. Evaluation (no randomization) runs on the nominal friction. Pushes and these terms rule
out the collection CUDA graph and masked resets (scripts/presets.sh: instanttrack_real).
"""

import dataclasses
import re

import mujoco
import numpy as np

from instanttrack.dr import DomainRandCfg
from instanttrack.g1 import g1_constants as g1

FRICTION = {  # joint regex -> (Fs, Fd)
    r".*_hip_pitch_joint|.*_hip_yaw_joint|waist_yaw_joint": (1.6, 0.16),
    r".*_hip_roll_joint|.*_knee_joint": (2.4, 0.24),
    r".*_wrist_pitch_joint|.*_wrist_yaw_joint": (0.6, 0.06),
    r".*_shoulder_.*|.*_elbow_joint|.*_wrist_roll_joint|.*_ankle_.*|waist_roll_joint|waist_pitch_joint": (0.6, 0.06),
}


def joint_friction(name: str) -> tuple[float, float]:
    hits = [v for pat, v in FRICTION.items() if re.fullmatch(pat, name)]
    assert len(hits) == 1, f"{name}: {len(hits)} friction entries"
    return hits[0]


SELF_GROUPS = (  # (body regex, contype, conaffinity) of the self-collision boxes; bit 1 = ground (unused by the boxes)
    (r".*_(shoulder_yaw|elbow|wrist_roll|wrist_pitch|wrist_yaw)_link", 2, 4),  # arms collide with the trunk and thighs
    (r"torso_link|pelvis|.*_hip_(pitch|roll|yaw)_link", 4, 2),
    (r".*_(knee|ankle_roll)_link", 8, 8),  # shins and feet collide with the other leg's
)
BOX_SCALE = 0.85  # boxes at 85 % of each collision mesh's bounding box, so they do not over-report contacts


def _self_collision_boxes(spec: mujoco.MjSpec):
    """Self-collision proxies: one box per collision mesh of the listed bodies, fitted to the mesh's bounding box in
    the body frame. Mesh-mesh contacts between 36 geoms run MuJoCo Warp out of memory with 4096 worlds; boxes are
    cheap. The meshes keep touching only the ground, the boxes only each other (and carry no mass: every body has an
    explicit inertial)."""
    m = spec.compile()
    boxes = []
    for g in range(m.ngeom):
        if not (m.geom_contype[g] or m.geom_conaffinity[g]) or m.geom_type[g] != mujoco.mjtGeom.mjGEOM_MESH:
            continue
        body = m.body(m.geom_bodyid[g]).name
        grp = [(ct, ca) for pat, ct, ca in SELF_GROUPS if re.fullmatch(pat, body)]
        if not grp:
            continue
        c, h = m.geom_aabb[g, :3], m.geom_aabb[g, 3:]
        R = np.zeros(9)
        mujoco.mju_quat2Mat(R, m.geom_quat[g])
        boxes.append((body, m.geom_pos[g] + R.reshape(3, 3) @ c, m.geom_quat[g].copy(), BOX_SCALE * h, *grp[0]))
    for body, pos, quat, half, ct, ca in boxes:
        spec.body(body).add_geom(type=mujoco.mjtGeom.mjGEOM_BOX, size=half, pos=pos, quat=quat, contype=ct,
                                 conaffinity=ca, group=3, rgba=[1, 0, 0, 0], mass=0)
    return len(boxes)


def get_spec() -> mujoco.MjSpec:
    spec = g1.get_spec()  # collision meshes touch only the ground (contype 0, conaffinity 1)
    _self_collision_boxes(spec)
    for side in ("left", "right"):  # same-leg shin/foot boxes touch through the ankle joints
        spec.add_exclude(bodyname1=f"{side}_knee_link", bodyname2=f"{side}_ankle_roll_link")
    for j in spec.joints:
        if j.name in g1.G1_JOINT_NAMES:
            fs, fd = joint_friction(j.name)
            j.frictionloss = fs
            j.damping = [fd, 0.0, 0.0]  # linear damping (the other two entries are MuJoCo's higher-order terms)
    return spec


ACTION_DELAY = (0, 4)  # physics steps of 5 ms: 0-20 ms from the policy to the motors (DDS, policy thread), per episode


def get_robot_cfg():
    cfg = g1.get_robot_cfg()
    acts = tuple(dataclasses.replace(a, delay_min_lag=ACTION_DELAY[0], delay_max_lag=ACTION_DELAY[1])
                 for a in cfg.articulation.actuators)  # fmt: skip
    return dataclasses.replace(cfg, spec_fn=get_spec, articulation=dataclasses.replace(cfg.articulation, actuators=acts))


_J = tuple(range(len(g1.G1_JOINT_NAMES)))

DR = DomainRandCfg(
    link_mass_range=(0.95, 1.15),
    # massless frames (sensors, logo, contour): pseudo-inertia is undefined for zero mass and inertia
    link_mass_exclude=("pelvis_contour_link", "logo_link", "imu_in_torso", "imu_in_pelvis", "d435_link", "mid360_link"),
    pd_gain_scale=((_J, (0.9, 1.1), (0.9, 1.1)),),
    armature_range=(0.4, 1.2),  # Unitree's model uses 0.01 everywhere, 0.4x the reflected inertia of the N7520-22
    com_mass_range=(0.9, 1.5),  # torso (com_body) mass, pseudo-inertia, with the CoM shift of com_range: Unitree's model
    # has a 9.6 kg torso (battery) against the URDF's 6.8 kg
    damping_range=(0.5, 2.0),
    frictionloss_scale_range=(0.5, 2.0),
    push_interval_s=(1.0, 3.0),
    push_velocity=(0.5, 0.5, 0.2, 0.52, 0.52, 0.78),
)

SPEC = dataclasses.replace(g1.SPEC, name="g1_real", dr=DR, robot_cfg=get_robot_cfg)
