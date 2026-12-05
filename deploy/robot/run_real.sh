#!/bin/bash
# InstantTrack controller on the real G1 (run on the robot's computer, from a terminal: the keys go to g1_ctrl).
#   bash ~/instanttrack_deploy/run_real.sh            # pre-flight checks, then g1_ctrl -n enP8p1s0
#   bash ~/instanttrack_deploy/run_real.sh --check    # checks only
#   bash ~/instanttrack_deploy/run_real.sh --release  # release the built-in control here first (asks "gantry")
# Before: robot on the gantry, Unitree's built-in controller damped or in zero torque (remote L2+B). g1_ctrl then
# releases the built-in control itself at start-up (unitree_rl_lab's go2::shutdown); no L2+R2 needed.
# Keys: 1 Passive (damping, any state) | 3 FixStand | 2 Velocity (walk; back from a motion) | 4-9, a-i motions.
set -u
D=$(cd "$(dirname "$0")" && pwd)
IF=${IF:-enP8p1s0}
G=$D/unitree_rl_lab/deploy/robots/g1_29dof
# ~/.bashrc sources ROS 2: its LD_LIBRARY_PATH (another libddsc) and CYCLONEDDS_URI (Wi-Fi interface) break the SDK
unset CYCLONEDDS_URI PYTHONPATH
export LD_LIBRARY_PATH=$D/install/lib
ok=1
ip link show "$IF" 2>/dev/null | grep -q "state UP" || { echo "[x] interface $IF is not up"; ok=0; }
ping -c1 -W1 192.168.123.161 >/dev/null 2>&1 && echo "[ok] motion board 192.168.123.161 reachable on $IF" || { echo "[x] motion board 192.168.123.161 not reachable"; ok=0; }
pgrep -x g1_ctrl >/dev/null && { echo "[x] another g1_ctrl is running (pid $(pgrep -x g1_ctrl | tr '\n' ' '))"; ok=0; }
REL=""; [ "${1:-}" = "--release" ] && REL=--release
env -u LD_LIBRARY_PATH /usr/bin/python3 "$D/check_mode.py" "$IF" $REL; rc=$?
case $rc in
  0) echo "[ok] built-in motion control released (debug mode)";;
  3) echo "[ok] built-in control limp (zero torque / damping): g1_ctrl will release it at start-up";;
  1) echo "[x] Unitree's built-in controller may be holding the robot: gantry, then damp it (L2+B), retry"; ok=0;;
  *) echo "[x] could not read the motion mode"; ok=0;;
esac
[ -x "$G/build/g1_ctrl" ] || { echo "[x] $G/build/g1_ctrl not built"; ok=0; }
[ $ok = 1 ] || { echo "pre-flight failed, not starting"; exit 1; }
[ "${1:-}" = "--check" ] && { echo "pre-flight passed"; exit 0; }
echo "starting g1_ctrl on $IF; logs: $G/log"
cd "$G/build" && exec ./g1_ctrl -n "$IF"
