"""Save the training scene of a robot (robot + flat ground, actuators, solver options) as one self-contained MuJoCo
binary model, for deploy/sim2sim.py --model training.

The model is compiled by mjlab exactly as training compiles it (instanttrack.env.make_scene_cfg / make_sim, one
world), with the solver options of training. The training physics step (5 ms, implicit PD actuators) is kept in the
file; sim2sim replaces the actuators by explicit PD torques at its own step.

    uv run python deploy/export_scene.py --out deploy/models/g1_training.mjb
"""

import argparse
import os

import mujoco
from mjlab.scene import Scene

from instanttrack.env import make_scene_cfg, make_sim
from instanttrack.robot import get_robot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--robot", default="g1")
    ap.add_argument("--out", default="deploy/models/g1_training.mjb")
    a = ap.parse_args()
    robot = get_robot(a.robot)
    model = Scene(make_scene_cfg(robot, 1), device="cpu").compile()
    o, cfg = model.opt, make_sim(robot).mujoco
    o.timestep = cfg.timestep
    o.integrator = getattr(mujoco.mjtIntegrator, "mjINT_" + cfg.integrator.upper())
    o.cone = getattr(mujoco.mjtCone, "mjCONE_" + cfg.cone.upper())
    o.solver = getattr(mujoco.mjtSolver, "mjSOL_" + cfg.solver.upper())
    o.iterations, o.ls_iterations, o.tolerance = cfg.iterations, cfg.ls_iterations, cfg.tolerance
    os.makedirs(os.path.dirname(a.out) or ".", exist_ok=True)
    mujoco.mj_saveModel(model, a.out, None)
    names = [model.actuator(i).name for i in range(model.nu)]
    print(f"wrote {a.out}: nq {model.nq}, nu {model.nu}, mujoco {mujoco.__version__}; actuators {names[:3]} ...")


if __name__ == "__main__":
    main()
