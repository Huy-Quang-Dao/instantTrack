"""Sim-to-sim check of in-place segments: every segment x condition x seed with deploy/sim2sim.py, in parallel.

Segments file: one segment per line, `<clip> <t0> - <t1>` (the output format of deploy/find_segments.py); the ONNX
of each clip is `<onnx_dir>/<clip>.onnx`. Writes a JSON list of [clip, t0, t1, condition, seed, sim2sim result] and
prints survival, floor radius (largest pelvis distance from the start, Unitree's model, median over seeds) and body
position error per segment.

    python deploy/segment_sweep.py segments.txt onnx_dir out.json [--seeds 4] [--workers 20]
"""

from __future__ import annotations

import argparse
import collections
import json
import os
import statistics
import subprocess
import sys
import tempfile
from concurrent.futures import ProcessPoolExecutor

HERE = os.path.dirname(os.path.abspath(__file__))
CONDITIONS = {  # deploy/sim2sim.py options on Unitree's G1 model
    "unitree": [],
    "latency20": ["--latency_ms", "20"],
    "noise1": ["--noise", "1"],
    "push": ["--push_every_s", "3", "--push_mps", "0.5"],
}


def run(job):
    clip, t0, t1, cond, seed, onnx_dir = job
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as f:
        js = f.name
    cmd = [sys.executable, os.path.join(HERE, "sim2sim.py"), os.path.join(onnx_dir, f"{clip}.onnx"), "--model", "unitree",
           "--start", str(t0), "--seconds", f"{t1 - t0:.2f}", "--seed", str(seed), "--json", js, *CONDITIONS[cond]]
    subprocess.run(cmd, capture_output=True)
    try:
        r = json.load(open(js))
    except (OSError, json.JSONDecodeError):
        r = {"failed": True, "why": "sim2sim did not finish"}
    os.unlink(js)
    return [clip, t0, t1, cond, seed, r]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("segments")
    ap.add_argument("onnx_dir")
    ap.add_argument("out")
    ap.add_argument("--seeds", type=int, default=4)
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    a = ap.parse_args()
    segs = []
    for line in open(a.segments):
        t = line.split()
        if len(t) >= 4:
            segs.append((t[0], float(t[1]), float(t[3])))
    jobs = [(c, t0, t1, k, s, a.onnx_dir) for c, t0, t1 in segs for k in CONDITIONS for s in range(a.seeds)]
    with ProcessPoolExecutor(a.workers) as ex:
        res = list(ex.map(run, jobs))
    json.dump(res, open(a.out, "w"))
    ok, travel, err = collections.defaultdict(collections.Counter), collections.defaultdict(list), collections.defaultdict(list)
    for c, t0, t1, cond, seed, r in res:
        ok[(c, t0, t1)][cond] += int(not r.get("failed", True))
        if cond == "unitree" and "travel_m" in r:
            travel[(c, t0, t1)].append(r["travel_m"])
            err[(c, t0, t1)].append(r["body_pos_err_cm"])
    n = len(CONDITIONS) * a.seeds
    for k, v in ok.items():
        tr = statistics.median(travel[k]) if travel[k] else float("nan")
        e = statistics.mean(err[k]) if err[k] else float("nan")
        print(f"{k[0]:26s} {k[1]:6.1f}-{k[2]:6.1f} s  survived {sum(v.values()):2d}/{n} {dict(v)}  radius {tr:.2f} m  body err {e:.1f} cm")


if __name__ == "__main__":
    main()
