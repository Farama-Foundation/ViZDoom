"""Scenario figures for the multi-agent section of the paper.

Usage: python paper_repro/plot_multiagent_scenarios.py SNAP_DIR OUT_DIR

Reads the snapshots written by paper_repro/capture_multiagent_scenario.py and
writes one PDF per scenario pair (main variant on top, its ablation below):
each row is a top-down view from the engine state plus every agent's
egocentric observation, in the style of figures/health_gathering.
"""

import pickle
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D
from matplotlib.patches import Polygon


if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


COLORS = ["#2a77d6", "#ec6a3a", "#1aa97a", "#e377a8"]
PIT_COLOR = "#b9dca4"  # nukage-green floor of the death pit
OBJECTS = {  # engine class -> (marker, colour, legend label)
    "Rocket": ("*", "#c0392b", "rocket"),
    "RedTorch": ("^", "#d62728", "red torch"),
    "GreenTorch": ("^", "#2ca02c", "green torch"),
}
PAIRS = {
    "duel": [
        ("multi_duel", "Duel", ["Agent 1", "Agent 2"], ["1", "2"]),
        ("multi_duel_hide_and_seek", "Hide and seek", ["Shooter", "Hider"], ["S", "H"]),
    ],
    "tag": [
        (
            "simple_tag",
            "Simple Tag",
            ["Hunter 1", "Hunter 2", "Hunter 3", "Prey"],
            ["H1", "H2", "H3", "P"],
        ),
        (
            "simple_tag_audio",
            "Simple Tag Audio",
            ["Hunter 1", "Hunter 2", "Hunter 3", "Prey"],
            ["H1", "H2", "H3", "P"],
        ),
    ],
    "communication": [
        (
            "simple_communication",
            "Simple Communication",
            ["Speaker", "Mover"],
            ["Speaker", "Mover"],
        ),
        (
            "simple_no_communication",
            "Simple No Communication",
            ["Speaker", "Mover"],
            ["Speaker", "Mover"],
        ),
    ],
}


def spectrogram(audio):
    from paper_repro.marl.envs.modalities.audio import stereo_spectrogram

    return stereo_spectrogram(audio, 120, 160)


def draw_map(ax, snap, labels, hidden=()):
    pits = snap.get("pits", [])
    pit_edge = {
        frozenset([tuple(a), tuple(b)])
        for ring in pits
        for a, b in zip(ring, ring[1:] + ring[:1])
    }
    for x1, y1, x2, y2, blocking in snap["lines"]:
        if blocking or frozenset([(x1, y1), (x2, y2)]) in pit_edge:
            ax.plot([x1, x2], [y1, y2], color="0.15", lw=1.0)
        else:
            ax.plot([x1, x2], [y1, y2], color="0.7", lw=0.6)
    handles = []
    for ring in pits:
        ax.add_patch(
            Polygon(ring, closed=True, facecolor=PIT_COLOR, edgecolor="none", zorder=1)
        )
    if pits:
        handles.append(
            Polygon(
                [(0, 0)], facecolor=PIT_COLOR, edgecolor="0.15", lw=0.6, label="pit"
            )
        )
    if snap.get("gates"):
        # only the gate on player 0's (the shooter's) side is closed by the map script
        sx, sy = snap["players"][0]["pos"]
        x1, y1, x2, y2 = min(
            snap["gates"],
            key=lambda g: abs((g[1] + g[3]) / 2 - sy) + abs((g[0] + g[2]) / 2 - sx),
        )
        ax.plot([x1, x2], [y1, y2], color="0.15", lw=1.0, ls=(0, (3, 2)), zorder=2)
        handles.append(
            Line2D([], [], color="0.15", lw=1.0, ls=(0, (3, 2)), label="gate")
        )
    seen = set()
    for name, x, y in snap["players"][0]["objects"]:
        if name in OBJECTS:
            marker, color, label = OBJECTS[name]
            h = ax.scatter(
                x, y, marker=marker, s=70, color=color, edgecolor="k", lw=0.5, zorder=3
            )
            if label not in seen:
                h.set_label(label)
                handles.append(h)
            seen.add(label)
    xs = [c for l in snap["lines"] for c in (l[0], l[2])]
    ys = [c for l in snap["lines"] for c in (l[1], l[3])]
    span = max(max(xs) - min(xs), max(ys) - min(ys))
    for i, p in enumerate(snap["players"]):
        x, y = p["pos"]
        a = np.deg2rad(p["angle"])
        style = dict(color=COLORS[i], zorder=4)
        ax.scatter(
            x,
            y,
            s=90,
            edgecolor="k",
            lw=0.8,
            **style,
            alpha=0.35 if i in hidden else 1.0,
        )
        ax.annotate(
            "",
            (x + 0.09 * span * np.cos(a), y + 0.09 * span * np.sin(a)),
            (x, y),
            arrowprops=dict(arrowstyle="->", color=COLORS[i], lw=1.6),
            zorder=4,
        )
        right = x < (max(xs) + min(xs)) / 2  # label towards the room centre
        dy = (
            0.05 if i % 2 == 0 else -0.05
        )  # alternate so nearby agents' labels don't collide
        ly = min(max(y + dy * span, min(ys) + 0.04 * span), max(ys) - 0.04 * span)
        ax.text(
            x + (1 if right else -1) * 0.05 * span,
            ly,
            labels[i],
            va="center",
            ha="left" if right else "right",
            color=COLORS[i],
            fontsize=7,
            fontweight="bold",
            zorder=5,
        )
    if handles:
        ax.legend(
            handles=handles,
            loc="upper center",
            bbox_to_anchor=(0.5, 0.0),
            ncol=len(handles),
            fontsize=6,
            frameon=False,
            handletextpad=0.3,
            columnspacing=0.8,
            handlelength=1.4,
        )
    ax.set_aspect("equal")
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_visible(False)


def view(ax, image, title, color):
    ax.imshow(image)
    ax.set_xticks([])
    ax.set_yticks([])
    for spine in ax.spines.values():
        spine.set_edgecolor(color)
        spine.set_linewidth(2.5)
    ax.set_title(title, color=color, fontsize=8, pad=2)


def audible_step(snap):
    """Latest step at which hunter 1 hears anything (the prey chirps every 10 tics)."""
    frames = snap["players"][0].get("frames")
    if not frames or frames[-1]["audio"] is None:
        return snap
    loud = [k for k, f in enumerate(frames) if np.abs(f["audio"]).max() > 0]
    if not loud:
        raise ValueError("no audible step in the audio snapshot")
    k = loud[-1]
    snap["players"] = [dict(p, **p["frames"][k]) for p in snap["players"]]
    return snap


def plot_pair(rows, snap_dir, out):
    snaps = [
        audible_step(pickle.loads((snap_dir / f"{name}.pkl").read_bytes()))
        for name, *_ in rows
    ]
    n_views = max(
        len(s["players"]) + (s["players"][0]["audio"] is not None) for s in snaps
    )
    fig = plt.figure(figsize=(1.9 + 1.75 * n_views, 2.0 * len(rows)))
    grid = fig.add_gridspec(
        len(rows),
        n_views + 1,
        width_ratios=[1.3] + [1] * n_views,
        wspace=0.08,
        hspace=0.25,
    )
    for r, ((name, title, labels, short), snap) in enumerate(zip(rows, snaps)):
        audio = snap["players"][0]["audio"] is not None
        ax = fig.add_subplot(grid[r, 0])
        draw_map(ax, snap, short, hidden=(3,) if audio else ())
        ax.set_title(f"{title}: top-down", fontsize=8, pad=2)
        for i, p in enumerate(snap["players"]):
            view(fig.add_subplot(grid[r, i + 1]), p["screen"], labels[i], COLORS[i])
        if audio:
            spec = spectrogram(snap["players"][0]["audio"])
            ax = fig.add_subplot(grid[r, len(snap["players"]) + 1])
            ax.imshow(
                np.concatenate([spec[..., 0], spec[..., 1]], axis=1),
                origin="lower",
                aspect="auto",
                cmap="magma",
            )
            ax.set_xticks([80, 240], ["left", "right"], fontsize=6)
            ax.set_yticks([])
            ax.set_title(f"{labels[0]}: audio", color=COLORS[0], fontsize=8, pad=2)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight", dpi=200)
    plt.close(fig)
    print(f"wrote {out}")


def main():
    snap_dir, out_dir = Path(sys.argv[1]), Path(sys.argv[2])
    plotted = 0
    for pair, rows in PAIRS.items():
        if all((snap_dir / f"{name}.pkl").exists() for name, *_ in rows):
            plot_pair(rows, snap_dir, out_dir / pair / "scenario.pdf")
            plotted += 1
        else:
            print(f"skipping {pair}: missing snapshots")
    if plotted == 0:
        raise FileNotFoundError(
            f"No complete scenario snapshot pairs found in {snap_dir}"
        )


if __name__ == "__main__":
    main()
