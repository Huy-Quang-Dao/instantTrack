# Fraction of reference frames in which the g1_real self-collision boxes interpenetrate by more than 2 mm, per clip.
#   PYTHONPATH=src .venv/bin/python report/selfpen.py results/real/selfpen.json lafan1_b48 lafan1_r48 lafan1_k34
import glob, json, os, sys
import mujoco, numpy as np
from instanttrack.g1_real import g1_real_constants as R
from instanttrack.g1 import g1_constants as g1
m = R.get_spec().compile(); d = mujoco.MjData(m)
box = np.array([m.geom_group[g] == 3 for g in range(m.ngeom)])
jadr = [m.jnt_qposadr[m.joint(n).id] for n in g1.G1_JOINT_NAMES]
out = {}
for name in sys.argv[2:]:
    res = {}
    for f in sorted(glob.glob(f"data/{name}/*.csv")):
        a = np.loadtxt(f, delimiter=",")[::2]
        hit = 0
        for row in a:
            d.qpos[:3] = row[:3]; d.qpos[3:7] = [row[6], row[3], row[4], row[5]]; d.qpos[jadr] = row[7:36]
            mujoco.mj_forward(m, d)
            hit += any(box[d.contact[i].geom1] and box[d.contact[i].geom2] and d.contact[i].dist < -0.002 for i in range(d.ncon))
        res[os.path.basename(f)[:-4]] = (hit, len(a))
    tot = sum(h for h, _ in res.values()) / sum(n for _, n in res.values())
    print(name, f"{100 * tot:.1f} % of frames")
    out[name] = res
json.dump(out, open(sys.argv[1], "w"))
