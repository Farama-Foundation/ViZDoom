"""Learning-curve and evaluation figures for the multi-agent section.

Usage: python paper_repro/plot_multiagent_results.py RESULTS_DIR FIGURES_DIR

RESULTS_DIR must contain:
  - ``training_metrics.csv`` (exported via ``paper_repro/export_wandb_offline_metrics.py``)
  - ``multiagent_5seed_summary.json`` (produced by ``paper_repro/aggregate_multiagent_5seed.py``)

Plots mean ± 1 SEM across the 5 seeds and writes
``FIGURES_DIR/{duel/results_row.pdf,tag/results.pdf,communication/results.pdf}``.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


BLUE, DARK_BLUE, ORANGE, GREEN, PURPLE, GREY = (
    "#2a77d6",
    "#174e78",
    "#ec6a3a",
    "#1aa97a",
    "#5b4bb7",
    "0.45",
)
plt.rcParams.update(
    {
        "font.size": 10,
        "axes.titlesize": 10.5,
        "axes.labelsize": 9.5,
        "xtick.labelsize": 8.5,
        "ytick.labelsize": 8.5,
        "legend.fontsize": 8.5,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.grid.axis": "y",
        "grid.color": "0.85",
        "axes.edgecolor": "0.6",
        "xtick.color": "0.25",
        "ytick.color": "0.25",
    }
)


def load_curves(path: Path) -> dict[tuple[str, str], np.ndarray]:
    curves: dict[tuple[str, str], list[tuple[float, float]]] = defaultdict(list)
    with path.open() as handle:
        for row in csv.DictReader(handle):
            curves[(row["run"], row["metric"])].append(
                (float(row["step"]), float(row["value"]))
            )
    return {k: np.array(sorted(v)).T for k, v in curves.items()}


def _lookup_curve(curves, run_id, metrics, max_step=None):
    if isinstance(metrics, str):
        metrics = (metrics,)
    for metric in metrics:
        if (run_id, metric) in curves:
            steps, values = curves[(run_id, metric)]
            keep = steps <= max_step if max_step else np.ones_like(steps, bool)
            return steps[keep] / 1e6, values[keep]
    derived = {
        "eval/hide_and_seek/shooter_success_rate": (
            "eval/hide_and_seek/capture_rate",
            "eval/hide_and_seek/hider_suicide_rate",
        ),
        "eval/hide_and_seek/hider_success_rate": (
            "eval/hide_and_seek/hider_win_rate",
            "eval/hide_and_seek/escape_rate",
        ),
    }
    for metric in metrics:
        if metric in derived:
            parts = derived[metric]
            if all((run_id, p) in curves for p in parts):
                x0, v0 = _lookup_curve(curves, run_id, parts[0], max_step=max_step)
                x1, v1 = _lookup_curve(curves, run_id, parts[1], max_step=max_step)
                return x0, v0 + np.interp(x0, x1, v1)
    raise KeyError(f"Missing {metrics} for run {run_id}")


def smooth(values, k=3):
    if k <= 1 or len(values) < 2:
        return values
    pad = np.pad(values, k // 2, mode="edge")
    return np.convolve(pad, np.ones(k) / k, mode="valid")[: len(values)]


def cohort_curve(curves, run_ids, metrics, max_step=None, grid=None, smooth_k=1):
    """Return (x, mean, sem) aligned across all runs in ``run_ids`` without extrapolating."""
    series = [_lookup_curve(curves, rid, metrics, max_step=max_step) for rid in run_ids]
    if len(series) == 1:
        x, y = series[0]
        return x, smooth(y, smooth_k), None
    x_min = max(s[0][0] for s in series)
    x_max = min(s[0][-1] for s in series)
    if grid is None:
        n_pts = max(len(s[0]) for s in series)
        grid = np.linspace(x_min, x_max, n_pts)
    else:
        grid = np.asarray(grid, dtype=np.float64)
        grid = grid[(grid >= x_min - 1e-9) & (grid <= x_max + 1e-9)]
        if grid.size == 0:
            grid = np.linspace(x_min, x_max, max(len(s[0]) for s in series))
        else:
            pts = [grid]
            if grid[0] - x_min > 1e-3:
                pts.insert(0, np.array([x_min]))
            if x_max - grid[-1] > 1e-3:
                pts.append(np.array([x_max]))
            grid = np.concatenate(pts)
    aligned = np.vstack([np.interp(grid, x, y) for x, y in series])
    if smooth_k > 1:
        aligned = np.vstack([smooth(row, smooth_k) for row in aligned])
    mean = aligned.mean(axis=0)
    sem = aligned.std(axis=0, ddof=1) / math.sqrt(len(series))
    return grid, mean, sem


def plot_band(ax, x, mean, sem, color, label, ls="-"):
    if sem is not None:
        ax.fill_between(x, mean - sem, mean + sem, color=color, alpha=0.18, lw=0)
    ax.plot(x, mean, color=color, lw=2.0, label=label, ls=ls)


def finish(
    fig,
    axes,
    ncol,
    out: Path,
    legend_x: float = 0.5,
    legend_y: float = -0.02,
    bottom_pad: float = 0.12,
):
    if axes:
        handles, labels = [], []
        for ax in axes:
            for h, label in zip(*ax.get_legend_handles_labels()):
                if label not in labels:
                    handles.append(h)
                    labels.append(label)
        if handles:
            fig.legend(
                handles,
                labels,
                loc="lower center",
                ncol=ncol,
                frameon=False,
                bbox_to_anchor=(legend_x, legend_y),
                columnspacing=1.2,
                handletextpad=0.5,
            )
    fig.tight_layout(rect=(0, bottom_pad if axes else 0, 1, 1), w_pad=1.0)
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, bbox_inches="tight")
    plt.close(fig)
    print(f"wrote {out}")


def bars(ax, items, colors, fontsize: float = 8.0, rotation: float = 26):
    xs = np.arange(len(items))
    y = np.array([v[0] for _, v in items])
    err = np.array([[v[0] - v[1], v[2] - v[0]] for _, v in items]).T
    ax.bar(xs, y, color=colors, width=0.65, yerr=err, capsize=2.5, error_kw={"lw": 0.9})
    ax.set_xticks(
        xs,
        [label for label, _ in items],
        rotation=rotation,
        ha="right" if rotation else "center",
        fontsize=fontsize,
    )


def _sem_tuple(stat: dict[str, float]) -> tuple[float, float, float]:
    m, s = float(stat["mean"]), float(stat["sem"])
    return (m, m - s, m + s)


def _hns_condition(hns_summary: dict, cond: str) -> dict:
    for mode in ("deterministic", "stochastic"):
        if cond in hns_summary.get(mode, {}):
            return hns_summary[mode][cond]
    raise KeyError(f"Missing Hide and Seek condition {cond!r}")


def duel(curves, out: Path, cohorts: dict, summary5: dict):
    fig, (a, b, c, d) = plt.subplots(1, 4, figsize=(10.6, 2.45))

    for tier, color in (("easy", "#7fd4b3"), ("medium", GREEN), ("hard", "#0e6b4d")):
        x, mean, sem = cohort_curve(
            curves,
            cohorts["duel"],
            f"eval/bot/{tier}/frag_diff_mean",
            max_step=2.55e6,
        )
        plot_band(a, x, mean, sem, color, f"vs. {tier} bot")
    a.axhline(0, color=GREY, ls="--", lw=0.8)
    a.set(
        title="Duel: vs. bots",
        xlabel="Environment steps (M)",
        ylabel="Frag difference",
        xlim=(0, 2.55),
        xticks=np.arange(0, 2.6, 0.5),
    )
    a.legend(fontsize=7.8, frameon=False, loc="lower right", handlelength=1.5)

    d5 = summary5["duel"]
    items = [
        ("easy bot", _sem_tuple(d5["bot_easy"]["frag_diff"])),
        ("med. bot", _sem_tuple(d5["bot_medium"]["frag_diff"])),
        ("hard bot", _sem_tuple(d5["bot_hard"]["frag_diff"])),
        ("itself", _sem_tuple(d5["self"]["frag_diff"])),
        ("random", _sem_tuple(d5["random"]["frag_diff"])),
        ("rand. frozen", _sem_tuple(d5["random[frozen]"]["frag_diff"])),
    ]
    bars(b, items, [GREEN] * 3 + [BLUE] * 2 + [GREY], fontsize=8.0, rotation=28)
    b.axhline(0, color=GREY, lw=0.8)
    b.set(title="Duel: final policy", ylabel="Frag difference")

    for metric, color, label in (
        ("shooter_success_rate", BLUE, "shooter wins (rocket kill at right)"),
        ("hider_suicide_rate", GREY, "hider falls into pit"),
        ("hider_success_rate", ORANGE, "hider survives"),
    ):
        x, mean, sem = cohort_curve(
            curves,
            cohorts["hns"],
            f"eval/hide_and_seek/{metric}",
            max_step=5.05e6,
            smooth_k=5,
        )
        plot_band(c, x, mean, sem, color, label)
    c.set(
        title="Hide and Seek: training",
        xlabel="Environment steps (M)",
        ylabel="Fraction of rounds",
        ylim=(-0.03, 1.03),
    )

    h5 = summary5["hns"]
    hns_rows = [
        ("shooter", _hns_condition(h5, "shooter_vs_random_hider")),
        ("sh. frozen", _hns_condition(h5, "shooter[frozen]_vs_random_hider")),
    ]
    for sigma in (0, 4, 8):
        hns_rows += [
            (f"{sigma}° learn", _hns_condition(h5, f"hider_vs_turret{sigma}")),
            (f"{sigma}° rand", _hns_condition(h5, f"random_hider_vs_turret{sigma}")),
        ]
    kill_sems = [row["kill"]["sem"] for _, row in hns_rows]
    xs, bottom = np.arange(len(hns_rows)), np.zeros(len(hns_rows))
    for key, color in (("kill", BLUE), ("pit", GREY), ("survive", ORANGE)):
        v = np.array([row[key]["mean"] for _, row in hns_rows])
        yerr = np.array(kill_sems) if key == "kill" else None
        d.bar(
            xs,
            v,
            bottom=bottom,
            color=color,
            width=0.65,
            yerr=yerr,
            capsize=2.0 if yerr is not None else 0,
            error_kw={"lw": 0.8},
        )
        bottom += v
    d.set_xticks(
        xs, [label for label, _ in hns_rows], rotation=30, ha="right", fontsize=7.8
    )
    d.set(
        title="Hide and Seek: final policy",
        ylabel="Fraction of rounds",
        ylim=(0, 1.05),
    )
    finish(fig, (c,), 3, out, legend_x=0.73, legend_y=-0.03, bottom_pad=0.14)


def tag(curves, out: Path, cohorts: dict, summary5: dict):
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(5.6, 2.55), gridspec_kw={"width_ratios": [1.0, 1.25]}
    )
    grid = np.linspace(0.0, 1.0, 11)
    for key, color, label in (
        ("tag_64", ORANGE, "Simple Tag"),
        ("audio_separate", BLUE, "Simple Tag Audio"),
    ):
        x, mean, sem = cohort_curve(
            curves,
            cohorts[key],
            "eval/tag/round_seconds",
            max_step=1.03e6,
            grid=grid,
        )
        plot_band(a, x, mean, sem, color, label)
    a.axhline(120, color=GREY, ls="--", lw=0.8)
    a.text(0.99, 122.5, "timeout", ha="right", va="bottom", fontsize=7.5, color=GREY)
    a.set(
        title="Capture time (training)",
        xlabel="Env. steps (M)",
        ylabel="Seconds (cap 120)",
        xlim=(-0.03, 1.02),
        xticks=np.arange(0, 1.01, 0.25),
        ylim=(0, 132),
    )
    a.legend(loc="center right", frameon=False, fontsize=8.0, handlelength=1.4)

    conds = [
        ("intact", "intact"),
        ("muted", "muted"),
        ("shuffled", "shuff."),
        ("blind", "blind"),
        ("blind_muted", "blind+\nmuted"),
    ]
    abl_690 = summary5["tag_audio"]["ablations"]
    abl_1380 = summary5.get("tag_audio_heldout_1380", {}).get("ablations")
    xs = np.arange(len(conds))
    if abl_1380:
        for offset, abl, color, label in (
            (-0.19, abl_690, BLUE, "train (690²)"),
            (0.19, abl_1380, DARK_BLUE, "held-out (1380²)"),
        ):
            y = np.array([abl[c]["round_seconds"]["mean"] for c, _ in conds])
            sem = np.array([abl[c]["round_seconds"]["sem"] for c, _ in conds])
            b.bar(
                xs + offset,
                y,
                0.36,
                yerr=np.vstack([sem, sem]),
                color=color,
                label=label,
                capsize=2.0,
                error_kw={"lw": 0.8},
            )
        b.set_xticks(xs, [label for _, label in conds], fontsize=8.0)
        b.set(
            title="Audio ablations (0.6M)",
            ylabel="Seconds to capture",
            ylim=(0, 74),
        )
        b.legend(loc="upper left", frameon=False, fontsize=7.8, handlelength=1.2)
        finish(fig, (), 1, out, bottom_pad=0.0)
    else:
        items = [(label, _sem_tuple(abl_690[c]["round_seconds"])) for c, label in conds]
        bars(b, items, [BLUE] * len(items), fontsize=8.0, rotation=0)
        b.set(title="Audio ablations (0.6M)", ylabel="Seconds to capture")
        finish(fig, (), 1, out, bottom_pad=0.0)


def communication(curves, out: Path, cohorts: dict, summary5: dict):
    fig, (a, b) = plt.subplots(
        1, 2, figsize=(5.6, 2.55), gridspec_kw={"width_ratios": [1.0, 1.3]}
    )
    metrics = ("eval/communication/success", "eval/relay/success")
    grid = np.linspace(0.0, 1.0, 11)
    for key, color, label in (
        ("chat", BLUE, "with chat"),
        ("nochat", ORANGE, "no chat (mobile)"),
    ):
        x, mean, sem = cohort_curve(
            curves, cohorts[key], metrics, max_step=1.03e6, grid=grid
        )
        plot_band(a, x, mean, sem, color, label)
    a.set_xlim(-0.03, 1.0)
    a.set_xticks(np.arange(0, 1.01, 0.25))
    a.axhline(0.5, color=GREY, ls="--", lw=1, label="50% chance")
    a.set(
        title="Training success",
        xlabel="Env. steps (M)",
        ylabel="Success rate",
        ylim=(-0.03, 1.05),
    )

    conds = [
        ("natural", "nat."),
        ("blocked", "block"),
        ("silence", "silent"),
        ("swap", "swap"),
        ("random", "rand."),
        ("random_mover", "rand.\nmover"),
    ]
    xs = np.arange(len(conds))
    for offset, name, color in ((-0.2, "chat", BLUE), (0.2, "nochat", ORANGE)):
        sp = summary5[f"comm_{name}"]["selfplay"]
        y = np.array([sp[c]["success"]["mean"] for c, _ in conds])
        sem = np.array([sp[c]["success"]["sem"] for c, _ in conds])
        b.bar(
            xs + offset,
            y,
            0.38,
            yerr=np.vstack([sem, sem]),
            color=color,
            capsize=2.0,
            error_kw={"lw": 0.8},
        )
        for x0, v in zip(xs + offset, y):
            if v < 0.05:
                b.text(x0, v + 0.04, f"{v:.2f}", ha="center", fontsize=7.2, color=color)
    b.axhline(0.5, color=GREY, ls="--", lw=1)
    b.set_xticks(xs, [label for _, label in conds], fontsize=7.8)
    b.set(
        title="Channel interventions",
        ylabel="Success rate",
        ylim=(0, 1.06),
    )
    finish(fig, (a,), 3, out, legend_x=0.5, legend_y=-0.04, bottom_pad=0.14)


def main():
    results, figures = Path(sys.argv[1]), Path(sys.argv[2])
    summary5_path = results / "multiagent_5seed_summary.json"
    if not summary5_path.is_file():
        raise FileNotFoundError(
            f"Missing {summary5_path}; run paper_repro/aggregate_multiagent_5seed.py first."
        )
    curves = load_curves(results / "training_metrics.csv")
    summary5 = json.loads(summary5_path.read_text())
    cohorts = summary5["runs"]
    if "duel" in summary5 and "hns" in summary5:
        duel(curves, figures / "duel" / "results_row.pdf", cohorts, summary5)
    if "tag_audio" in summary5:
        tag(curves, figures / "tag" / "results.pdf", cohorts, summary5)
    if "comm_chat" in summary5 and "comm_nochat" in summary5:
        communication(
            curves, figures / "communication" / "results.pdf", cohorts, summary5
        )


if __name__ == "__main__":
    main()
