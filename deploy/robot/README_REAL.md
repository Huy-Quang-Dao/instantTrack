# InstantTrack on the real G1

Launcher for the robot's computer (the G1's Jetson). Build the controller there from Unitree's public repositories
(unitree_sdk2 b7fec60, unitree_rl_lab 4960b84) plus the InstantTrack overlay, as `deploy/setup.sh` does, in a folder
of its own (for example `~/instanttrack_deploy`), and copy these files next to it:

    install/                       unitree_sdk2 + CycloneDDS (this build only)
    unitree_rl_lab/deploy/robots/g1_29dof/build/g1_ctrl
    unitree_rl_lab/deploy/robots/g1_29dof/config/config.yaml     FSM, keys, motions (deploy/make_config.py)
    unitree_rl_lab/deploy/robots/g1_29dof/config/policy/instanttrack/*.onnx
    unitree_rl_lab/deploy/thirdparty/onnxruntime-linux-aarch64-1.22.0
    run_real.sh, check_mode.py     launcher with pre-flight checks

ONNX Runtime for aarch64: the 1.22.0 C/C++ package, or `libonnxruntime.so.1.22.0` from the `onnxruntime==1.22.0`
manylinux aarch64 wheel with the headers of any 1.22.0 package.

## Run

1. Robot on the gantry, feet just above the floor. Remote in hand.
2. Damp Unitree's built-in controller (remote L2+B) or leave it in zero torque. `g1_ctrl` releases the built-in
   control itself at start-up (unitree_rl_lab: `go2::shutdown`); no debug-mode button sequence is needed.
3. On the robot's computer (`ssh -t unitree@192.168.123.164` over the robot cable, or over Wi-Fi):

       bash ~/instanttrack_deploy/run_real.sh            # pre-flight checks, then g1_ctrl -n enP8p1s0
       bash ~/instanttrack_deploy/run_real.sh --check    # checks only

   It refuses to start if the interface or the motion board is unreachable, another `g1_ctrl` runs, or Unitree's
   built-in controller is in a state other than zero torque / damping (it may be holding the robot up).
4. Keys in that terminal: `3` FixStand -> lower the gantry until the feet carry the weight -> `2` Velocity (Unitree's
   walking policy, keeps balance) -> a motion key. The motion returns to Velocity at its end; `2` returns early; `1`
   damps (any state). Remote: L2+B Passive, L2+Up FixStand, R1+X Velocity, L2(2s)+Up/Down/Left/Right motions 4-7.

| key | segment (LAFAN1) | key | segment |
|---|---|---|---|
| 4 | dance2_subject1 9.5-22.5 s | c | dance2_subject4 88.5-111.4 s |
| 5 | dance2_subject1 56.5-69.9 s | d | dance2_subject3 40.5-57.6 s |
| 6 | dance2_subject3 165-176.2 s | e | dance1_subject3 6-30.1 s |
| 7 | dance1_subject2 13-23.4 s | f | sprint1_subject2 131-141.1 s |
| 8 | dance2_subject5 26.5-40.3 s | g | dance2_subject4 213-224.1 s |
| 9 | fight1_subject3 127.5-146.8 s | h | walk1_subject5 231.5-241.7 s |
| a | fightAndSports1_subject4 63-85.6 s | i | walk1_subject2 29-39.4 s |
| b | walk1_subject5 216-227.8 s |   |   |

Start with the segments that stay closest to their start point: `e`, `f`, `b`, `4`. The hard hand-over back to
Velocity jolts the robot (see deploy/README.md, "Hand-over to Velocity"); keep the gantry rope slack, not removed.

Safety in State_InstantTrack: NaN, a tilt above 1.3 rad, or a tilt error over the training termination -> Passive;
joint targets clipped to the joint limits. With `log: true` (make_config.py --log) each run writes a CSV log to
g1_29dof/log/.

Checks on the robot's computer: observation C++ vs Python 4.8e-7 (500 cases, test_obs_parity.py against the robot's
build); every policy loads with ONNX Runtime 1.22, one step 3.9 ms mean, 8.3 ms worst of 200 (`ort_bench.py`; the
50 Hz budget is 20 ms).
