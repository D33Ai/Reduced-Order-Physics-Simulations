"""Regenerate the three manuscript figures from the released episode and results.

From the study root: python paper/figures.py
"""
import json
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from data import load


FIG_DIR = ROOT / "paper" / "figures"
INK = "#223440"
MUTED = "#526370"
GRID = "#DBE3E6"
TEAL = "#007275"
ORANGE = "#AD4E1A"
BLUE = "#326BA4"
VIOLET = "#665993"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8.8, "axes.labelcolor": INK,
    "axes.edgecolor": MUTED, "text.color": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.labelsize": 9.2, "xtick.labelsize": 8.2,
    "ytick.labelsize": 8.6, "axes.titlesize": 10.2, "axes.titleweight": "bold",
    "svg.fonttype": "path", "svg.hashsalt": "bearing-study-figures-v1", "axes.titlecolor": INK, "axes.linewidth": 0.65, "pdf.fonttype": 42,
    "savefig.facecolor": "white", "figure.facecolor": "white",
})


def save(fig, name):
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    fig.savefig(FIG_DIR / f"{name}.pdf",
                metadata={"Title": name, "Creator": "paper/figures.py", "CreationDate": None})
    fig.savefig(FIG_DIR / f"{name}.svg", metadata={"Title": name, "Date": None})
    plt.close(fig)


def task():
    data = load("test", 2048)
    clean = np.vstack((data["history"][0], data["future"][0]))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 3.12))
    fig.subplots_adjust(left=.075, right=.975, top=.86, bottom=.24, wspace=.23)
    for ax, key, title, color, offsets in zip(
        axes, ("visual", "telemetry"), ("A   Visual sensor", "B   Telemetry sensor"),
        (TEAL, ORANGE), (((7, 5), (-16, -13), (-21, 4)), ((7, 2), (-17, -13), (-20, 2)))
    ):
        track = data[key][0]
        ax.set_title(title, loc="left", pad=8, color=color)
        ax.set(xlim=(-.55, 8.55), ylim=(-.52, 8.5), xticks=(0, 2, 4, 6, 8),
               yticks=(0, 2, 4, 6, 8), xlabel="Grid x", ylabel="Grid y")
        ax.set_aspect("equal", adjustable="box")
        ax.set_axisbelow(True)
        ax.grid(color=GRID, linewidth=.6)
        ax.tick_params(length=2.3, pad=2.8)
        ax.plot(*clean.T, color=MUTED, linestyle="--", linewidth=1.3, marker=".",
                markersize=4, zorder=2)
        ax.plot(*track.T, color=color, linewidth=1.6, marker="o",
                markersize=4.4, markeredgewidth=.6, markeredgecolor="white", zorder=3)
        for t, (point, offset) in enumerate(zip(track, offsets)):
            ax.annotate(f"t{t}", point, xytext=offset, textcoords="offset points", fontsize=8.4,
                        color=color, fontweight="bold", zorder=5)
        ax.plot(*clean[-1], marker="*", color=INK, markersize=10.5, zorder=4, clip_on=False)
        ax.annotate("t5", clean[-1], xytext=(6, 2), textcoords="offset points",
                    color=INK, fontsize=8.5, fontweight="bold")
    handles = [Line2D([], [], color=MUTED, linestyle="--", marker=".", label="True trajectory"),
               Line2D([], [], color=INK, marker="*", linewidth=0, markersize=9, label="True endpoint")]
    fig.legend(handles=handles, loc="lower center", bbox_to_anchor=(.5, .0), ncol=2,
               frameon=False, handlelength=2.3, columnspacing=2)
    save(fig, "task")


def geometry():
    result = json.loads((ROOT / "artifacts/geometry.json").read_text())["checkpoints"]
    fields = ("anchor_probe", "pca3_ridge", "random_exemplar_probes_mean",
              "shuffled_readout_targets_probes_mean")
    names = ("Answer anchors", "Top 3 PCs", "Random anchors", "Shuffled labels")
    fig, axes = plt.subplots(1, 3, figsize=(6.6, 2.55), sharey=True)
    fig.subplots_adjust(left=.22, right=.982, top=.82, bottom=.26, wspace=.13)
    for ax, kind, label in zip(axes, ("cnn", "world", "mlp"), ("CNN", "Recurrent world", "Joint MLP")):
        ax.set_title(label, pad=8)
        ax.set(ylim=(3.47,-.48), xlim=(-.077,1.05), xticks=(0, .5, 1), xticklabels=("0", "0.5", "1"))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=.65)
        ax.axvline(0, color=MUTED, linewidth=.8)
        ax.spines[["top","left","right"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=3, pad=3)
        ax.set_yticks(range(4), labels=names)
        for i, (field, col) in enumerate(zip(fields, (TEAL, BLUE, VIOLET, MUTED))):
            vals = [result[f"{kind}_{seed}"]["splits"]["test"][field]["r2"] for seed in (11,29,47)]
            ax.hlines(i, min(vals), max(vals), color=col, linewidth=1.4)
            for val, offset in zip(vals, (-.10, 0, .10)):
                ax.scatter(val, i + offset, s=20, color=col, edgecolor="white", linewidth=.45, zorder=4)
    fig.text(.60, .055, "Held-out fidelity to each model’s answer (R²)", ha="center", fontsize=9.1)
    save(fig, "geometry")


def attribution():
    audit = json.loads((ROOT / "artifacts/path_audit.json").read_text())
    rec = next(r for r in audit["records"] if r["episode"] == 0 and r["axis"] == 0 and r["offset"] == -1)
    frame = np.sum(rec["integrated_remove_add_xy_by_frame"], axis=1)
    net = np.array(rec["edited_output"]) - rec["base_output"]
    np.testing.assert_allclose(frame.sum(axis=0), net, atol=1e-12)
    values = np.vstack((frame, net))
    fig, axes = plt.subplots(1, 2, figsize=(6.6, 2.62), sharey=True)
    fig.subplots_adjust(left=.16, right=.974, top=.82, bottom=.25, wspace=.29)
    for dim, (ax, col) in enumerate(zip(axes, (TEAL, ORANGE))):
        ax.set_title(f"{'A' if dim==0 else 'B'}   Change in predicted {'x' if dim==0 else 'y'}", loc="left", pad=9)
        ax.set(xlim=(-1.95,1.65), ylim=(3.52,-.52), xticks=(-1,0,1), yticks=range(4),
               yticklabels=("Frame t0","Frame t1","Frame t2","Net change"))
        ax.set_axisbelow(True)
        ax.grid(axis="x", color=GRID, linewidth=.6)
        ax.axvline(0, color=MUTED, linewidth=.8)
        ax.axhline(2.5, color=GRID, linewidth=.85)
        ax.spines[["top","right","left"]].set_visible(False)
        ax.tick_params(axis="y", length=0, pad=5)
        ax.tick_params(axis="x", length=2.5)
        ax.barh(np.arange(4), values[:,dim], color=[col,col,col,INK], height=.43, zorder=2)
        for j, v in enumerate(values[:,dim]):
            side = 1 if v >= 0 else -1
            ax.text(v + side*.055, j, f"{v:+.2f}".replace("-", "−"), va="center",
                    ha="left" if side > 0 else "right", color=INK, fontsize=8.7,
                    fontweight="bold" if j==3 else "normal")
    fig.text(.56,.052,"Signed displacement (grid cells)",ha="center",fontsize=9.2)
    save(fig,"attribution")


if __name__ == "__main__":
    task()
    geometry()
    attribution()
