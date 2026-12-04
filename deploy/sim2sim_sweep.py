"""Sim-to-sim robustness sweep: every exported policy x a set of conditions, in parallel CPU processes.

Conditions (deploy/sim2sim.py options):
  training        the training scene, nominal
  unitree         Unitree's G1 model (joint damping, friction loss, other masses), nominal
  latency20       unitree + 20 ms from observation to applied targets
  noise1          unitree + training's observation noise
  gains           unitree + per-joint motor gain errors of +-15 %
  heavy           unitree + every link 5 % heavier
  slippery        unitree + floor friction x0.5
  push            unitree + 0.5 m/s horizontal kicks every 3 s
  all             unitree + latency 20 ms, noise, gains +-15 %, 5 % heavier, kicks every 3 s

    python deploy/sim2sim_sweep.py policies/*.onnx --seconds 60 --out results/sim2sim/sweep
writes <out>.json (every run) and <out>.md (survival and tracking error per policy set and condition).
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CONDITIONS = {
    "training": ["--model", "training", "--model_path", os.path.join(HERE, "models", "g1_real_training.mjb")],
    "unitree": ["--model", "unitree"],
    "latency20": ["--model", "unitree", "--latency_ms", "20"],
    "noise1": ["--model", "unitree", "--noise", "1"],
    "gains": ["--model", "unitree", "--gain_jitter", "0.15"],
    "heavy": ["--model", "unitree", "--mass_scale", "1.05"],
    "slippery": ["--model", "unitree", "--friction", "0.5"],
    "push": ["--model", "unitree", "--push_every_s", "3", "--push_mps", "0.5"],
    "latency5": ["--model", "unitree", "--latency_ms", "5"],
    "latency10": ["--model", "unitree", "--latency_ms", "10"],
    "friction07": ["--model", "unitree", "--friction", "0.7"],
    "all": ["--model", "unitree", "--latency_ms", "20", "--noise", "1", "--gain_jitter", "0.15", "--mass_scale", "1.05",
            "--push_every_s", "3", "--push_mps", "0.5"],
}  # fmt: skip


def run(onnx: str, cond: str, extra: list[str], seed: int) -> dict:
    cmd = [sys.executable, os.path.join(HERE, "sim2sim.py"), onnx, *CONDITIONS[cond], *extra, "--seed", str(seed)]
    out = subprocess.run(cmd, capture_output=True, text=True)
    lines = [ln for ln in out.stdout.strip().split("\n") if ln.startswith("{")]
    if not lines:
        return {"onnx": os.path.basename(onnx), "condition": cond, "seed": seed, "error": out.stderr[-500:]}
    r = json.loads(lines[-1])
    r.update(condition=cond, seed=seed)
    return r


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("onnx", nargs="+")
    ap.add_argument("--conditions", default=",".join(CONDITIONS))
    ap.add_argument("--seconds", type=float, default=None)
    ap.add_argument("--start", type=float, default=0.0)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--workers", type=int, default=os.cpu_count() // 2)
    ap.add_argument("--label", default=None, help="name of this policy set in the table")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    extra = ["--start", str(a.start)] + (["--seconds", str(a.seconds)] if a.seconds else [])
    jobs = [(o, c, s) for o in a.onnx for c in a.conditions.split(",") for s in range(a.seeds)]
    with ThreadPoolExecutor(a.workers) as ex:
        res = list(ex.map(lambda j: run(j[0], j[1], extra, j[2]), jobs))
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    json.dump(res, open(a.out + ".json", "w"), indent=1)
    label = a.label or os.path.basename(a.out)
    lines = [f"| {label} | " + " | ".join(a.conditions.split(",")) + " |", "|---|" + "---|" * len(a.conditions.split(","))]
    row_s, row_e = ["survived"], ["joint err (deg) / body err (cm)"]
    for c in a.conditions.split(","):
        rs = [r for r in res if r["condition"] == c and "error" not in r]
        ok = [r for r in rs if not r["failed"]]
        row_s.append(f"{len(ok)}/{len(rs)}")
        row_e.append(f"{sum(r['joint_rmse_deg'] for r in ok) / len(ok):.1f} / {sum(r['body_pos_err_cm'] for r in ok) / len(ok):.1f}" if ok else "—")
    lines += ["| " + " | ".join(row_s) + " |", "| " + " | ".join(row_e) + " |"]
    errors = [r for r in res if "error" in r]
    if errors:
        lines.append(f"\n{len(errors)} runs errored, e.g. {errors[0]['error'][-200:]}")
    open(a.out + ".md", "w").write("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
