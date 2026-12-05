# Real-robot results: InstantTrack + blinkReactor

Logs behind the real-robot section of the project page (https://huy-quang-dao.github.io/instantTrack/real/) and the
technical report. Every policy here is `scripts/presets.sh: instanttrack_real` (robot `g1_real`, 15 minutes on one
RTX 5090, seed 0) unless a row says otherwise.

## Training data

| set | source | clips |
|---|---|---|
| `lafan1_r48` | blinkReactor `retarget_real` (Unitree joint friction, self-collisions), LAFAN1 human motion, checkpoint 24k | 48 |
| `lafan1_b48` | blinkReactor `retarget_ema_prox` (frictionless, no self-collisions), LAFAN1 human motion | 48 |
| `lafan1_b34`, `lafan1_k34` | an earlier blinkReactor export, and the public kinematic G1 retarget of the same 34 clips | 34 |

Frames in which the robot's own boxes interpenetrate by more than 2 mm (`g1_real` self-collision proxies, every second
frame, `report/selfpen.py`, per clip in `selfpen.json`): 29.0 % in `lafan1_k34`, 26.9 % in `lafan1_b48`, 0.5 % in
`lafan1_r48`.

## Training (`training/`)

Evaluation of every checkpoint on all 48 clips (no randomization): normalized return and failed clips.

| minutes | 3 | 6 | 9 | 12 | 15 |
|---|---|---|---|---|---|
| `lafan1_r48` | 0.695 / 17 | 0.782 / 9 | 0.861 / 0 | 0.867 / 0 | 0.868 / 0 |
| `lafan1_b48` | 0.677 / 16 | 0.812 / 3 | 0.859 / 0 | 0.862 / 0 | 0.869 / 0 |

## Sim-to-sim robustness (`sweeps/`)

`deploy/sim2sim_sweep.py`, CPU MuJoCo with explicit PD at 1 kHz, 7 clips x 4 seeds per condition (60 s per run),
conditions: the training scene, Unitree's G1 model (`unitree_mujoco` scene_29dof.xml: other masses, armature, joint
damping and friction), and on Unitree's model 10 / 20 ms latency, observation noise, motor gain errors of +-15 %,
links 5 % heavier, kicks of 0.5 m/s every 3 s, floor friction x0.7. A run fails at the training evaluator's
termination. "5 clips" leaves out `jumps1_subject1` and `sprint1_subject2` (jumps and a 5.5 m/s sprint that a small
floor area rules out anyway).

Effect of the data, same policy configuration:

| data | all runs | 5 clips | Unitree's model, nominal |
|---|---|---|---|
| `lafan1_b48` (`data_b48_retarget_ema_prox`) | 229 / 252 | 165 / 180 | 28 / 28 |
| `lafan1_r48` (`data_r48_retarget_real`) | **240 / 252** | **178 / 180** | 28 / 28 |

Per clip (36 runs each), `lafan1_r48` vs `lafan1_b48`: dance1_subject1 36 / 36, dance2_subject1 36 / 30,
fight1_subject2 34 / 32, jumps1_subject1 26 / 32, run1_subject2 36 / 36, sprint1_subject2 36 / 32, walk1_subject1
36 / 31. The jumps clip is the one that gets worse.

Domain randomization ladder (`ladder*`, data `lafan1_b34`; each step adds terms to `g1_real`, written as the
development went, so steps 1-3 are not reproducible from the final code):

| step | `g1_real` | training | all runs | 5 clips | Unitree's model, nominal |
|---|---|---|---|---|---|
| 1 | Unitree joint friction (friction loss, damping) and its randomization | 1.5 h | 49 / 252 | 41 / 180 | 4 / 28 |
| 2 | + self-collisions (box proxies) | 1.5 h | 165 / 252 | 133 / 180 | 26 / 28 |
| 3 | + command delay 0-20 ms | 15 min | 195 / 252 | 169 / 180 | 19 / 28 |
| 4 | + torso mass x0.9-1.5, armature x0.4-1.2 (final `g1_real`) | 15 min | 228 / 252 | 175 / 180 | 28 / 28 |

The plain `g1` robot (no randomization, frictionless, no self-collisions) on the public kinematic retarget
(`no_dr_kinematic`, 3 clips x 1 seed): 9 / 27, 1 / 3 on Unitree's model.

## In-place segments (`segments/`)

`deploy/find_segments.py` (pelvis within 0.8-1 m of the start, 10-25 s, calm upright start) and
`deploy/segment_sweep.py` (Unitree's model nominal, 20 ms latency, observation noise, pushes; 4 seeds). The 15
segments checked are listed in `deploy/README.md`; 14 survive 16 of 16 runs, dance2_subject3 165 s 15 of 16. Seven of
them ran on the real G1: keys 4, 5, 7, 9, c, d, e. Not used: jumps1_subject5 226 s (15 of 16, jumps), pushAndStumble1_subject2 207.5 s (16 of 16, but a stumble).

## Hand-over (`handover/`)

`deploy/sim_dds.py --release_s 13` with the real controller binary (`g1_ctrl -n lo`), Unitree's G1 model, keys as on
the robot (FixStand, standing controller, motion; the motion returns to the standing controller); the gantry is
released 3 s before the motion. `deploy/handover_report.py` gives the peak torque command over the motor effort limit
and the peak joint speed in the 1.5 s after the policy takes over (entry) and after it hands back (exit).

| standing controller | segments | falls | entry torque / limit | exit torque / limit |
|---|---|---|---|---|
| Unitree's Velocity walking policy (`velocity/`, hard switch) | 8 (keys 4-b) | 0 | 0.90-2.18 | 3.29-6.60 |
| a standing controller with the policy's actuator gains (`standing/`) | 15 (keys 4-i) | 0 | 0.75-3.07 | 0.62-3.08 |

Velocity's gains are about three times the policy's (knee 150 vs 99 N m/rad, arms 40 vs 14) and its default pose
differs (knee 0.3 vs 0.67 rad). On the real robot the G1 once fell backwards right after returning to Velocity; the
real-robot videos use the standing controller with the policy's gains, which is not part of this release.
Experiments not in the release: cross-fading Velocity in over 1 s made 3 of the 8 segments fall in the same test
(Velocity over-reacts to a command that is only partly applied); over 0.3 s, none.

## Robot computer

ONNX Runtime 1.22 on the G1's Jetson (aarch64, one thread): 3.9 ms per policy step on average, 8.3 ms at most over
200 steps (budget 20 ms at 50 Hz). Observation of the C++ controller on the robot vs `deploy/policy.py`: largest
difference 4.8e-7 over 500 random cases.
