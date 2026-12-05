"""Figures of the technical report, from the logs in results/real/ (run from the repository root).

    .venv/bin/python report/make_figures.py
"""

import csv
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, ORANGE, AQUA = "#257de0", "#f47230", "#00b894"  # categorical slots 1-3 (validated light-surface palette)
INK, INK2, GRID = "#1d1d1f", "#6e6e73", "#e5e5ea"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.edgecolor": INK2, "axes.labelcolor": INK, "xtick.color": INK2,
    "ytick.color": INK2, "axes.linewidth": 0.6, "legend.frameon": False, "legend.fontsize": 7.5,
})
R = "results/real"


def style(ax, grid_axis="y"):
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis=grid_axis, color=GRID, lw=0.6)
    ax.set_axisbelow(True)


def bars(ax, groups, series, colors, labels, width=0.38):
    x = np.arange(len(groups))
    for k, (vals, c, lab) in enumerate(zip(series, colors, labels)):
        off = (k - (len(series) - 1) / 2) * width
        ax.bar(x + off, vals, width, color=c, label=lab, edgecolor="white", linewidth=1.0)
    ax.set_xticks(x, groups)


# 1. self-penetration of the training data, per clip
sp = json.load(open(f"{R}/selfpen.json"))
fig, ax = plt.subplots(figsize=(3.8, 2.5))
sets = [("lafan1_k34", "kinematic", AQUA), ("lafan1_b48", "physics-aware,\nidealized robot", ORANGE),
        ("lafan1_r48", "physics-aware,\nreal-robot model", BLUE)]
rng = np.random.default_rng(0)
for i, (k, lab, c) in enumerate(sets):
    v = np.array([100 * h / n for h, n in sp[k].values()])
    tot = 100 * sum(h for h, _ in sp[k].values()) / sum(n for _, n in sp[k].values())
    ax.scatter(i + rng.uniform(-0.17, 0.17, len(v)), v, s=11, color=c, alpha=0.75, edgecolor="white", linewidth=0.4, zorder=3)
    ax.plot([i - 0.28, i + 0.28], [tot, tot], color=INK, lw=1.4, zorder=4)
    ax.text(i, max(v.max(), tot) + 4, f"{tot:.1f} %", ha="center", fontsize=7.5, color=INK, fontweight="bold")
ax.set_xticks(range(3), [s[1] for s in sets], fontsize=7.5)
ax.set_ylabel("self-penetrating frames (%)")
ax.set_xlim(-0.5, 2.5); ax.set_ylim(-3, 105)
style(ax)
fig.tight_layout(); fig.savefig("report/figs/selfpen.pdf"); plt.close(fig)

# 2. sim-to-sim survival by condition, two data sets
cond_names = {"training": "training\nscene", "unitree": "robot\nmodel", "latency10": "latency\n10 ms", "latency20": "latency\n20 ms",
              "noise1": "obs.\nnoise", "gains": "gains\n±15 %", "heavy": "links\n+5 %", "push": "pushes", "friction07": "floor\nfriction ×0.7"}


def by_condition(path):
    rows = json.load(open(path))
    out = {}
    for r in rows:
        s = r["settings"]
        if s["model"] == "training":
            k = "training"
        elif s["latency_ms"] == 10:
            k = "latency10"
        elif s["latency_ms"] == 20:
            k = "latency20"
        elif s["noise"] > 0:
            k = "noise1"
        elif s["gain_jitter"] > 0:
            k = "gains"
        elif s["mass_scale"] != 1:
            k = "heavy"
        elif s["push_every_s"] > 0:
            k = "push"
        elif s["friction"] != 1:
            k = "friction07"
        else:
            k = "unitree"
        ok, n = out.get(k, (0, 0))
        out[k] = (ok + (not r["failed"]), n + 1)
    return out


b = by_condition(f"{R}/sweeps/data_b48_retarget_ema_prox.json")
r = by_condition(f"{R}/sweeps/data_r48_retarget_real.json")
keys = list(cond_names)
fig, ax = plt.subplots(figsize=(6.9, 2.4))
bars(ax, [cond_names[k] for k in keys], [[100 * b[k][0] / b[k][1] for k in keys], [100 * r[k][0] / r[k][1] for k in keys]],
     [ORANGE, BLUE], ["trained on idealized-robot retargeting", "trained on real-robot-model retargeting"])
ax.set_ylabel("runs survived (%)"); ax.set_ylim(0, 100)
ax.legend(loc="lower center", ncol=2, bbox_to_anchor=(0.5, 1.0))
style(ax)
fig.tight_layout(); fig.savefig("report/figs/sweep_conditions.pdf"); plt.close(fig)

# 3. training curves
fig, axs = plt.subplots(1, 2, figsize=(6.9, 2.1))
for run, lab, c in [("b48_s0", "idealized-robot retargeting", ORANGE), ("r48_s0", "real-robot-model retargeting", BLUE)]:
    rows = list(csv.DictReader(open(f"{R}/training/{run}/eval.csv")))
    m = [60 * float(x["train_wall_h"]) for x in rows]
    axs[0].plot(m, [float(x["norm_return"]) for x in rows], "-o", color=c, label=lab, ms=4, lw=1.6, mec="white", mew=0.6)
    axs[1].plot(m, [int(x["n_failed"]) for x in rows], "-o", color=c, label=lab, ms=4, lw=1.6, mec="white", mew=0.6)
axs[0].set_ylabel("normalized return"); axs[1].set_ylabel("failed clips (of 48)")
for a in axs:
    a.set_xlabel("training time (min, one RTX 5090)"); a.set_xlim(0, 16); style(a, "both")
axs[1].legend(loc="upper right")
fig.tight_layout(); fig.savefig("report/figs/training.pdf"); plt.close(fig)

# 4. training-robot ladder
steps = ["friction", "+ self-\ncollisions", "+ command\ndelay", "+ mass,\narmature"]
files = ["ladder1_friction", "ladder2_self_collision", "ladder3_delay", "ladder4_mass_armature"]
allr, nom = [], []
for f in files:
    rows = json.load(open(f"{R}/sweeps/{f}.json"))
    allr.append(100 * sum(not x["failed"] for x in rows) / len(rows))
    c = by_condition(f"{R}/sweeps/{f}.json")["unitree"]
    nom.append(100 * c[0] / c[1])
fig, ax = plt.subplots(figsize=(3.3, 2.3))
bars(ax, steps, [nom, allr], [AQUA, BLUE], ["independent robot model, nominal", "all 9 conditions"])
for i, v in enumerate(allr):
    ax.text(i + 0.19, v + 1.5, f"{v:.0f}", ha="center", fontsize=7, color=INK)
ax.set_ylabel("sim-to-sim runs survived (%)"); ax.set_ylim(0, 112)
ax.legend(loc="upper left")
style(ax)
fig.tight_layout(); fig.savefig("report/figs/ladder.pdf"); plt.close(fig)

print("figures written")
