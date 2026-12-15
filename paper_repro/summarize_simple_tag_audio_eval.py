"""Summarize evaluation shards, check starts, and bootstrap matched episode pairs."""

import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np


def key(row):
    return (Path(row["hunter_checkpoint"]).stem, row["mode"], row["ablation"])


def require_audio(summary):
    for row in summary:
        active = row["bins"].get("all", {}).get("metrics", {}).get("stft_active", {})
        if active.get("sum", 0) <= 0:
            raise ValueError(
                f"No received encoded audio in {key(row)}. "
                "Audio ablation comparison invalid; check OpenAL runtime."
            )


def validate_summaries(root):
    paths = sorted(root.rglob("summary.json"))
    if not paths:
        raise ValueError("No completed shard summaries")
    for path in paths:
        require_audio(json.loads(path.read_text()))


def wilson(catches, count):
    if not count:
        return [None, None]
    z = 1.96
    p = catches / count
    center = (p + z * z / (2 * count)) / (1 + z * z / count)
    radius = (
        z * np.sqrt(p * (1 - p) / count + z * z / (4 * count**2)) / (1 + z * z / count)
    )
    return [float(center - radius), float(center + radius)]


def paired_round_seconds(first, second, seeds):
    delta = np.asarray(
        [
            first[s]["round_seconds"] - second[s]["round_seconds"]
            for s in seeds
            if first[s].get("round_seconds") is not None
            and second[s].get("round_seconds") is not None
        ],
        dtype=float,
    )
    ci = [None, None]
    if len(delta):
        rng = np.random.default_rng(42)
        boot = rng.choice(delta, (5000, len(delta)), replace=True).mean(axis=1)
        ci = np.quantile(boot, [0.025, 0.975]).tolist()
    return {
        "round_seconds_pairs": len(delta),
        "round_seconds_difference": float(delta.mean()) if len(delta) else None,
        "round_seconds_paired_bootstrap_95ci": ci,
    }


def mean_round_seconds(rows):
    seconds = [r["round_seconds"] for r in rows if r.get("round_seconds") is not None]
    return float(np.mean(seconds)) if seconds else None


def paired_difference(first, second, bad_seeds):
    seeds = sorted((first.keys() & second.keys()) - bad_seeds)
    delta = np.asarray(
        [int(first[s]["caught"]) - int(second[s]["caught"]) for s in seeds], dtype=float
    )
    if not len(delta):
        return {"pairs": 0}
    rng = np.random.default_rng(42)
    boot = rng.choice(delta, (5000, len(delta)), replace=True).mean(axis=1)
    return {
        "pairs": len(delta),
        "capture_difference": float(delta.mean()),
        "paired_bootstrap_95ci": np.quantile(boot, [0.025, 0.975]).tolist(),
        **paired_round_seconds(first, second, seeds),
    }


def validate_probe(row):
    if not row["rgb_identical"] or not row["prey_identical"]:
        raise ValueError("Audio-only intervention changed RGB or prey input")
    if row.get("blind_audio_identical") is False:
        raise ValueError("Blind intervention changed hunter audio")
    if any(
        a not in ("intact", "muted", "shuffled")
        for a in row.get("rgb_identical_ablations", ("intact", "muted", "shuffled"))
    ):
        raise ValueError("RGB invariant must cover only audio controls")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("input", type=Path)
    parser.add_argument("--require-audio", action="store_true")
    args = parser.parse_args()
    if args.require_audio:
        validate_summaries(args.input)
    episode_paths = sorted(args.input.rglob("episodes.jsonl"))
    if not episode_paths:
        raise ValueError("No episode records found")
    groups = defaultdict(list)
    reference, bad_seeds = {}, set()
    for path in episode_paths:
        for line in path.read_text().splitlines():
            row = json.loads(line)
            groups[key(row)].append(row)
            if "initial_poses" in row:
                seed = row["seed"]
                poses = row["initial_poses"]
                if seed in reference and any(
                    not np.allclose(reference[seed][a], poses[a], rtol=0, atol=1e-4)
                    for a in reference[seed]
                ):
                    bad_seeds.add(seed)
                reference.setdefault(seed, poses)
    summaries, valid = [], {}
    for condition, rows in sorted(groups.items()):
        good = [r for r in rows if r["valid"] and r["seed"] not in bad_seeds]
        if len({r["seed"] for r in rows}) != len(rows):
            raise ValueError(
                f"Duplicate seeds in {condition}. Summarize separate runs separately"
            )
        valid[condition] = {r["seed"]: r for r in good}
        catches = sum(r["caught"] for r in good)
        summaries.append(
            {
                "condition": condition,
                "recorded": len(rows),
                "valid_matched_start": len(good),
                "invalid": sum(r["status"] == "invalid" for r in rows),
                "censored": sum(r["status"] == "censored" for r in rows),
                "capture_rate": catches / len(good) if good else None,
                "wilson_95ci": wilson(catches, len(good)),
                "round_seconds": mean_round_seconds(good),
            }
        )
    comparisons = []
    for condition in valid:
        checkpoint, mode, ablation = condition
        if ablation not in ("intact", "blind"):
            continue
        changes = (
            ("muted", "shuffled", "blind") if ablation == "intact" else ("blind_muted",)
        )
        for change in changes:
            other = (checkpoint, mode, change)
            if other in valid:
                comparisons.append(
                    {
                        "first": condition,
                        "second": other,
                        **paired_difference(valid[condition], valid[other], bad_seeds),
                    }
                )
        other = (checkpoint, "sampled", "intact")
        if ablation == "intact" and mode == "deterministic" and other in valid:
            comparisons.append(
                {
                    "first": condition,
                    "second": other,
                    **paired_difference(valid[condition], valid[other], bad_seeds),
                }
            )
    checkpoints = sorted(
        {k[0] for k in valid}, key=lambda name: int(name.split("_")[-1])
    )
    if len(checkpoints) > 1:
        for mode in ("deterministic", "sampled"):
            first, second = (checkpoints[-1], mode, "intact"), (
                checkpoints[0],
                mode,
                "intact",
            )
            if first in valid and second in valid:
                comparisons.append(
                    {
                        "first": first,
                        "second": second,
                        **paired_difference(valid[first], valid[second], bad_seeds),
                    }
                )
    probe_values = defaultdict(lambda: defaultdict(list))
    for path in episode_paths:
        with path.with_name("diagnostics.jsonl").open() as stream:
            for line in stream:
                row = json.loads(line)
                condition = key(row)
                if row["type"] != "same_observation" or row["seed"] not in valid.get(
                    condition, {}
                ):
                    continue
                validate_probe(row)
                for ablation, comparison in row["comparisons"].items():
                    if comparison["available"]:
                        for metric in (
                            "total_variation",
                            "argmax_changed",
                            "intact_entropy",
                        ):
                            probe_values[condition][f"{ablation}_{metric}"].extend(
                                comparison[metric]
                            )
    probes = [
        {
            "condition": condition,
            "metrics": {
                metric: {"count": len(values), "mean": float(np.mean(values))}
                for metric, values in metrics.items()
            },
        }
        for condition, metrics in sorted(probe_values.items())
    ]
    result = {
        "conditions": summaries,
        "paired_comparisons": comparisons,
        "same_observation_probes": probes,
        "mismatched_start_seeds": sorted(bad_seeds),
        "limitations": (
            "Frozen deterministic latest prey receives ALL intact inputs; same seeds/initial poses, "
            "not identical closed-loop RGB trajectories. RGB invariance applies only to intact/muted/shuffled; "
            "blind zeros hunter RGB while preserving audio, blind_muted zeros all hunter channels. "
            "round_seconds measures time-to-catch capped by timeout, including timeout rounds, "
            "not caught-only duration. Timing differences are mean(first) minus mean(second) "
            "over matched episodes with timing in both conditions; negative means first is faster. "
            "round_seconds_pairs reports timing availability separately from capture pairs. "
            "CI resamples episodes, not overlapping audio buffers. Small pilots and multiple comparisons "
            "are exploratory. Shuffling samples past same-episode hunter stereo stacks and is not a "
            "pure loudness-preserving bearing intervention."
        ),
    }
    (args.input / "report.json").write_text(json.dumps(result, indent=2))
    lines = [
        "# Frozen-prey audio evaluation",
        "",
        result["limitations"],
        "",
        f"Mismatched-start seeds excluded: {sorted(bad_seeds)}",
        "",
        "| Hunters | Actions | Ablation | Valid episodes | Capture (95% Wilson CI) | Capped time-to-catch (s) |",
        "|---|---|---|---:|---:|---:|",
    ]
    for row in summaries:
        rate, ci = row["capture_rate"], row["wilson_95ci"]
        estimate = "N/A" if rate is None else f"{rate:.1%} ({ci[0]:.1%}–{ci[1]:.1%})"
        seconds = (
            "N/A" if row["round_seconds"] is None else f"{row['round_seconds']:.1f}"
        )
        lines.append(
            f"| {' | '.join(row['condition'])} | {row['valid_matched_start']} | {estimate} | {seconds} |"
        )
    lines += [
        "",
        "Full paired differences and same-observation policy sensitivity are in `report.json`. Distance/bearing signal metrics are in `signal_bins.csv`; counts are overlapping buffers, not independent samples.",
        "",
    ]
    (args.input / "report.md").write_text("\n".join(lines))
    with (args.input / "signal_bins.csv").open("w") as stream:
        writer = csv.writer(stream)
        writer.writerow(
            [
                "checkpoint",
                "mode",
                "ablation",
                "bin",
                "buffers",
                "metric",
                "count",
                "mean",
            ]
        )
        for path in sorted(args.input.rglob("summary.json")):
            for row in json.loads(path.read_text()):
                for label, data in row["bins"].items():
                    for metric, values in data["metrics"].items():
                        writer.writerow(
                            [
                                *key(row),
                                label,
                                data["count"],
                                metric,
                                values["count"],
                                values["mean"],
                            ]
                        )
    print("\n".join(lines))


if __name__ == "__main__":
    main()
