"""Pre-flight check of Unitree's built-in motion control (sport / ai mode).

    check_mode.py [IF]             read only: exit 0 when no mode is active (low-level control allowed); exit 3 when a
                                   mode is active but its controller holds no posture (FSM 0 zero torque or 1
                                   damping): g1_ctrl releases it itself at start-up (unitree::robot::go2::shutdown, as
                                   in unitree_rl_lab), so the robot stays limp; exit 1 when a mode is active and its
                                   controller may be holding the robot up; exit 2 when the robot does not answer
    check_mode.py [IF] --release   release the active mode (what L2+R2 on the remote does), only when the built-in
                                   controller holds no posture (FSM 0 zero torque or 1 damping) and after the operator
                                   confirms that the robot hangs on the gantry
"""
import sys
import time

from unitree_sdk2py.core.channel import ChannelFactoryInitialize
from unitree_sdk2py.comm.motion_switcher.motion_switcher_client import MotionSwitcherClient

args = [a for a in sys.argv[1:] if not a.startswith("--")]
release = "--release" in sys.argv
ChannelFactoryInitialize(0, args[0] if args else "enP8p1s0")
ms = MotionSwitcherClient(); ms.SetTimeout(5.0); ms.Init()


def mode():
    code, d = ms.CheckMode()
    return None if code != 0 else (d or {}).get("name", "")


name = mode()
if name is None:
    print("no answer from the motion switcher"); sys.exit(2)
print(f"motion mode: {name!r}")
if not name:
    sys.exit(0)

from unitree_sdk2py.g1.loco.g1_loco_client import LocoClient  # noqa: E402

loco = LocoClient(); loco.SetTimeout(3.0); loco.Init()
code, fsm = loco.GetFsmId()
if code != 0 or fsm not in (0, 1):
    print(f"built-in FSM {fsm} (code {code}): the robot may be held up by Unitree's controller; damp it first (L2+B)")
    sys.exit(1)
print(f"built-in FSM {fsm} ({'zero torque' if fsm == 0 else 'damping'})")
if not release:
    sys.exit(3)
if input("Robot hanging on the gantry? Type 'gantry' to release the built-in control: ").strip() != "gantry":
    print("not released"); sys.exit(1)
for _ in range(3):
    ms.ReleaseMode()
    time.sleep(2)
    if mode() == "":
        print("released: motion mode ''"); sys.exit(0)
print(f"still in mode {mode()!r}; use L2+R2 on the remote"); sys.exit(1)
