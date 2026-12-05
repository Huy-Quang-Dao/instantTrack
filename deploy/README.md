# Deploying InstantTrack on the Unitree G1

This folder takes a trained InstantTrack policy to the robot in three checked steps:

1. **Export** the policy with one reference motion baked in (`tools/export_onnx.py`).
2. **Sim-to-sim** on CPU MuJoCo, first in-process (`deploy/sim2sim.py`, fast, many conditions), then through the
   robot's own DDS interface with the real controller binary (`deploy/sim_dds.py` + `g1_ctrl`).
3. **Sim-to-real**: the same `g1_ctrl` binary and config, on the robot's network interface.

The controller is Unitree's [unitree_rl_lab](https://github.com/unitreerobotics/unitree_rl_lab) deploy framework (FSM,
Passive / FixStand / Velocity states, DDS, joystick) at a pinned commit, built from Unitree's public repositories by
`deploy/setup.sh`, plus one new FSM state, `State_InstantTrack`, and keyboard transitions
([`deploy/unitree_rl_lab/`](unitree_rl_lab/), copied over the clone). Nothing else is needed on the robot side: the
ONNX file carries the network, the motion and every constant (gains, default pose, action scale, joint limits).

```
 tools/export_onnx.py ──> clip.onnx ──┬──> deploy/sim2sim.py      CPU MuJoCo, robot-side loop in Python (policy.py)
                                      │
                                      └──> g1_ctrl (C++) ──DDS──┬──> deploy/sim_dds.py   simulated G1   (--network lo)
                                           State_InstantTrack    └──> Unitree G1          real robot     (--network eth0)
```

## Setup

```bash
sudo apt install -y libeigen3-dev libboost-program-options-dev libyaml-cpp-dev libspdlog-dev libfmt-dev
bash deploy/setup.sh                       # -> deploy/third_party: Unitree repos, unitree_sdk2, g1_ctrl, simenv
uv run python deploy/export_scene.py       # -> deploy/models/g1_training.mjb (training scene for sim2sim)
```

`setup.sh` builds everything under `deploy/third_party` (no `sudo make install`) and ends with the observation parity
test: the C++ observation of the controller against `deploy/policy.py` (500 random cases, max difference ~5e-7).
`uv run python deploy/test_obs_training.py` checks `deploy/policy.py` against the training observation
(`instanttrack.mdp.MDP.obs`, ~2e-6).

## Train a policy for the robot

The `g1` robot of the paper results randomizes only floor friction, encoder offsets and the torso's center of mass,
has no joint friction and no self-collisions. Two gaps showed up in `sim2sim.py` on Unitree's own G1 model:

1. **Joint friction.** A `g1` policy that tracks a dance on the training model falls on Unitree's model because of its
   joint damping and friction loss (removing either one fixes it).
2. **Self-collisions.** A policy trained with friction still fell on 24 of 28 runs there (7 clips x 4 headings):
   Unitree's model, like the robot, has self-collisions (arms against the torso, hands against the thighs, knees
   together), and switching them off there brings it to 9/9 on the clips tested. The references themselves
   interpenetrate in 3-5 % of their frames, since neither retargeting simulates self-collisions.

Train deployment policies with the `g1_real` robot (preset `instanttrack_real`): the nominal joint friction of
Unitree's actuator model (unitree_rl_lab `unitree_actuators.py`, per motor type), self-collisions between box proxies
of the arms, trunk and thighs, and legs, and randomization of joint friction and damping (x0.5-2), armature, link
masses (+15 %: the real robot is heavier than the URDF), motor gains and pushes:

```bash
bash scripts/train.sh instanttrack_real real_s0 --seed 0 --max_hours 1.5 --motion_dir <motions>
```

## Export

```bash
G1=deploy/third_party/unitree_rl_lab/deploy/robots/g1_29dof
uv run python tools/export_onnx.py --robot g1_real --ckpt logs/real_s0/ckpt_XXXXXX.pt \
    --motion data/lafan1_g1/dance1_subject1.csv --out $G1/config/policy/instanttrack/dance1_subject1.onnx
```

One ONNX file per motion (about 60 MB). Inputs `obs_history (1, 10, 99)` and `time_step (1, 1)`; outputs the
actions, the reference at that frame and the next frame's reference pelvis orientation. The metadata keeps only the
run directory's name, no absolute paths.

## Sim-to-sim, in-process

```bash
PY=deploy/third_party/simenv/bin/python
$PY deploy/sim2sim.py $G1/config/policy/instanttrack/dance1_subject1.onnx --model unitree --video dance.mp4
$PY deploy/sim2sim_sweep.py $G1/config/policy/instanttrack/*.onnx --seconds 60 --out results/sim2sim/sweep
```

`sim2sim.py` simulates the robot as the hardware runs it: explicit PD torques at 1 kHz clipped at each motor's
torque limit (training used implicit PD at 5 ms), targets at 50 Hz, observations from the encoders and the pelvis IMU
only, an arbitrary initial heading (the controller must align the reference to it), and the controller's sequence:
the robot stands in the default pose on a soft gantry (standing in for Velocity's balance) → gantry released, policy
from that pose (`--entry fixstand --prelude_s 2` instead: FixStand pose, prelude to the start pose). `--model unitree` is
Unitree's G1 model from `unitree_mujoco` (independent masses, armature, joint damping and friction loss);
`--model training` is the training scene. Options add latency, observation noise, motor gain errors, mass, floor
friction and pushes; `sim2sim_sweep.py` runs a fixed set of these conditions for many policies in parallel.

## Sim-to-sim through DDS (the real controller)

Two terminals; the second is the controller exactly as on the robot, with the simulated robot on the loopback
interface:

```bash
# terminal 1: simulated G1 on DDS (lowstate 500 Hz, PD of the latest lowcmd at 1 kHz); gantry released when the
# controller switches to the policy's gains
$PY deploy/sim_dds.py --release_s -1 --duration 120 --video dds.mp4
# terminal 2
python deploy/make_config.py $G1/config/policy/instanttrack/*.onnx --root $G1 --out $G1/config/config.yaml
cd $G1/build && ./g1_ctrl --network lo
#   3 FixStand, 2 Velocity (walking policy balances), 4 first motion (5, 6, ... the next), 1 Passive at any time
```

Unitree's C++ simulator works the same way (`setup.sh` builds it with MuJoCo 3.3.6 and sets it to the G1, domain 0,
`lo`, and `deploy/unitree_mujoco.patch`): `cd deploy/third_party/unitree_mujoco/simulate/build && ./unitree_mujoco`.
The patch makes its elastic band start with the feet on the ground (`band_length: 1.1`, the band carries about half
the weight) and let go by itself when the controller switches to Velocity or a motion (`band_auto_release: 1`);
in its window `7` / `8` still shorten / lengthen the band, `9` toggles it, Backspace resets the robot.

The FSM, the safety checks, the timing and the DDS messages are those of the robot; only the robot is simulated.
The motion state logs every step to `log/<state>_<time>.csv` when `log: true` (`make_config.py --log`).

## Motions for a small space

LAFAN1 clips are minutes long and travel across a room. `deploy/find_segments.py` finds the parts that stay within
a radius of where they start (default 1 m, 10-30 s) and start calm and upright, so that the policy can take over
from Velocity standing still; `make_config.py clip.onnx@t0:t1` plays one segment per key (the same ONNX, from
`time_start` to `time_end`). Check each segment in `sim2sim.py --start t0 --seconds D`: `travel_m` is the floor
radius the simulated robot actually used (tracking adds some drift to the reference's).

```bash
python deploy/find_segments.py data/lafan1_r48/*.csv --radius 0.8 --min_s 10 --max_s 25 --top 2
python deploy/make_config.py $G1/config/policy/instanttrack/dance2_subject1.onnx@9.5:22.5 ... --root $G1 --out $G1/config/config.yaml
```

The 15 segments checked for the real G1 (blinkReactor real-robot retarget `data/lafan1_r48`, policy
`instanttrack_real`, 15 minutes of training); keys 4, 5, 7, 9, c, d and e ran on the robot. Floor radius: largest pelvis distance from the start in sim-to-sim on Unitree's model;
each segment survives 16 of 16 runs (Unitree's model nominal, 20 ms latency, observation noise, pushes; 4 seeds),
except dance2_subject3 165 s, 15 of 16 (one fall under pushes):

| key | segment | radius | key | segment | radius |
|---|---|---|---|---|---|
| 4 | dance2_subject1 9.5-22.5 s | 0.5 m | c | dance2_subject4 88.5-111.4 s | 0.7 m |
| 5 | dance2_subject1 56.5-69.9 s | 0.7 m | d | dance2_subject3 40.5-57.6 s | 0.7 m |
| 6 | dance2_subject3 165-176.2 s | 0.7 m | e | dance1_subject3 6-30.1 s | 0.3 m |
| 7 | dance1_subject2 13-23.4 s | 1.2 m | f | sprint1_subject2 131-141.1 s | 0.3 m |
| 8 | dance2_subject5 26.5-40.3 s | 1.0 m | g | dance2_subject4 213-224.1 s | 0.7 m |
| 9 | fight1_subject3 127.5-146.8 s | 0.9 m | h | walk1_subject5 231.5-241.7 s | 0.7 m |
| a | fightAndSports1_subject4 63-85.6 s | 1.1 m | i | walk1_subject2 29-39.4 s | 0.9 m |
| b | walk1_subject5 216-227.8 s | 0.4 m |   |   |   |

## Keys and buttons

```
Passive --3--> FixStand --2--> Velocity --4..9, a..z--> motion --(finished, or 2)--> Velocity
```

| Keyboard (terminal of `g1_ctrl`) | Joystick (Unitree remote) | Action |
|---|---|---|
| `1` | L2 + B | Passive (damping), from any state |
| `3` | L2 + up | FixStand (from Passive; from Velocity) |
| `2` | R1 + X | Velocity, Unitree's walking policy (from FixStand); during a motion: stop it, back to Velocity |
| `4` … `9`, then `a` … `z` | L2 (hold 2 s) + up / down / left / right | motion 1, 2, … (from Velocity) |

As with unitree_rl_lab's Mimic states, a motion starts from Velocity, whose walking policy keeps the robot balanced
on its feet, and returns to it when it finishes. The keyboard transitions are configured per state in
`config.yaml` (`keyboard_transitions: {Target: "key"}`), next to Unitree's joystick `transitions`. The overlay also
fixes unitree_rl_lab's keyboard reader, which replayed the last key forever once stdin closed (a closed terminal or
SSH session would re-trigger the last transition).

## What `State_InstantTrack` does

1. **Prelude** (optional, `prelude_s` > 0; default 0): the joint targets move from the last command to the
   reference pose of the start frame with FixStand's gains, then hold `hold_s`. With 0, the policy starts from the
   pose Velocity left the robot in (sim2sim: the same tracking errors as with a 2 s prelude).
2. **Policy** (50 Hz, its own thread; the FSM writes the latest targets at 1 kHz): the policy's gains are set; the
   reference heading is rotated to the robot's IMU heading at this moment; each step reads the encoders and the
   pelvis IMU, builds the observation (`InstantTrackObs.h`), runs the ONNX model and sets the targets
   `q0 + action_scale * action`, clipped at the joint limits.
3. **Finish**: after the end frame (`time_end`, default the end of the motion), hand over to `on_finish` (Velocity).

Safety: a fall, detected as the training evaluator terminates (the pelvis tilt differs from the reference's by more
than `max_tilt_error`, 0.8 in the z axis's vertical component, so motions that bend over are not cut) or a tilt above
`max_tilt` (1.3 rad) whatever the reference, a non-finite action, or lost low-level state switch to Passive (damping); slow inference (> 10 ms) and control-loop overruns are logged. The state is reachable only from Velocity.

## On the robot

> Read this before the first run. Start with short, slow motions and the robot on a gantry.

`deploy/robot/` holds the launcher used on the robot's computer (`run_real.sh`, `check_mode.py`, its README): it
unsets the ROS 2 environment that the robot's `~/.bashrc` may load (another `libddsc`, a CycloneDDS configuration on
the Wi-Fi interface), checks the robot network, that no other `g1_ctrl` runs and that Unitree's built-in controller
is limp (zero torque or damping), then starts `g1_ctrl` on the robot's internal interface (`enP8p1s0` on the G1's
Jetson). `g1_ctrl` links its own CycloneDDS with RPATH, so the ROS one cannot be loaded instead.

1. **Network.** Robot computer: `ssh unitree@192.168.123.164` over the robot cable (a computer address in
   192.168.123.x, not .161 or .164), or over Wi-Fi.
2. **Robot mode.** With the robot suspended on the gantry, damp Unitree's built-in controller (L2 + B) or leave it
   in zero torque. `g1_ctrl` releases the built-in control itself at start-up (unitree_rl_lab's `go2::shutdown`).
3. **Start.** `bash run_real.sh`; the robot is in Passive (damping).
4. **Stand.** `3` (or L2 + up): FixStand, then lower the gantry until the feet carry the weight with a slack rope.
5. **Balance.** `2` (or R1 + X): Velocity, Unitree's walking policy, holds the robot on its feet.
6. **Motion.** A motion key. Keep a hand on `1` (Passive) and on the gantry.
7. **Stop.** `2` back to Velocity at any time, `1` for damping. A finished motion returns to Velocity.

**Hand-over to Velocity.** Velocity's motor gains are about three times the policy's (knee 150 vs 99 N m/rad, arms
40 vs 14) and its default pose differs (knee 0.3 vs 0.67 rad); the switch back after a motion is a hard one. In DDS
sim-to-sim on Unitree's model the peak torque command at that switch reaches 3.3-6.6 times the motor limit on the 8
first segments (0.9-2.2 when entering a motion), and on the real robot the G1 once fell backwards right after
returning to Velocity. The hardware runs on the project page therefore start and end each motion in a separate
whole-body standing controller of ours that uses the policy's actuator gains; it is not part of this release.
Cross-fading Velocity in over 1 s made 3 of 8 segments fall in DDS sim-to-sim (Velocity does not know that its
command is only partly applied and over-reacts), so the release keeps Unitree's hard switch.

Logging: `make_config.py --log` writes every step of a motion (index, inference time, observation, action) to
`log/<state>_<time>.csv`.

## Files

| File | |
|---|---|
| `policy.py` | robot-side policy loop in Python: ONNX policy, observation, heading alignment (reference for the C++) |
| `sim2sim.py`, `sim2sim_sweep.py` | CPU MuJoCo sim-to-sim, robustness sweep |
| `sim_dds.py` | simulated G1 on DDS for the real controller |
| `export_scene.py` | training scene as a MuJoCo binary model |
| `make_config.py` | controller `config.yaml` for a set of policies (keys, buttons) |
| `test_obs_parity.py`, `test_obs_training.py` | C++ = Python = training observation |
| `setup.sh` | clone Unitree's repositories at pinned commits, build, apply the overlay |
| `find_segments.py` | segments of a clip that stay in a small floor area and start calm and upright |
| `robot/` | launcher with pre-flight checks for the robot's computer, ONNX timing check |
| `unitree_rl_lab/` | overlay: `State_InstantTrack`, `InstantTrackObs.h`, keyboard transitions, CMake, parity test |

The overlay's modified upstream files (`FSMState.h`, `main.cpp`, `CMakeLists.txt`) keep Unitree's Apache-2.0
notice and say what changed; the new files are part of InstantTrack (MIT).
