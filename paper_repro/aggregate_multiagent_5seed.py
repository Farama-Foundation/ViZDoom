"""Aggregate 5-seed multi-agent evaluation outputs into mean ± SEM summaries.

Usage:
    python paper_repro/aggregate_multiagent_5seed.py RESULTS_DIR

Reads ``5seed/manifest.json`` under RESULTS_DIR and writes
``multiagent_5seed_summary.json`` containing per-seed values, 5-seed means, and
standard errors of the mean (SEM, ddof=1 / sqrt(n)) for all main-text figures
and appendix tables.
"""

from __future__ import annotations

import json
import math
import re
import sys
from pathlib import Path

import numpy as np


_CHECKPOINT_STEP_RE = re.compile(r"checkpoint_(\d+)")


def mean_sem(values: list[float]) -> dict[str, object]:
    arr = np.asarray(values, dtype=np.float64)
    n = int(arr.size)
    if n == 0:
        raise ValueError("Cannot compute mean/SEM of an empty sequence")
    mean = float(arr.mean())
    sem = float(arr.std(ddof=1) / math.sqrt(n)) if n > 1 else 0.0
    return {"mean": mean, "sem": sem, "n": n, "per_seed": [float(v) for v in arr]}


def _checkpoint_step(path: Path) -> int:
    match = _CHECKPOINT_STEP_RE.search(path.as_posix())
    return int(match.group(1)) if match else -1


def _parse_duel_md(path: Path) -> dict[str, dict[str, float]]:
    text = path.read_text()
    blocks = [b for b in text.split("## checkpoint ") if "(deterministic)" in b]
    if not blocks:
        raise ValueError(f"No deterministic checkpoint table in {path}")
    block = blocks[-1].split("\n## ")[0]
    rows: dict[str, dict[str, float]] = {}
    for line in block.splitlines():
        cells = [c.strip() for c in line.split("|")[1:-1]]
        if len(cells) >= 7 and cells[5].startswith("["):
            rows[cells[0]] = {
                "frags": float(cells[2]),
                "deaths": float(cells[3]),
                "frag_diff": float(cells[4].split()[0]),
                "win_rate": float(cells[6]),
            }
    if not rows:
        raise ValueError(f"No condition rows parsed from {path}")
    return rows


def _parse_duel_summary_json(path: Path) -> dict[str, dict[str, float]]:
    data = json.loads(path.read_text())
    table = data["table"]
    if not isinstance(table, dict) or not table:
        raise ValueError(f"Empty or invalid table in {path}")
    # Evaluator schema: table[str(step)][mode][condition] -> metrics.
    nested_steps = [
        (int(step_key), modes["deterministic"])
        for step_key, modes in table.items()
        if str(step_key).isdigit()
        and isinstance(modes, dict)
        and isinstance(modes.get("deterministic"), dict)
    ]
    if not nested_steps:
        raise ValueError(f"No deterministic entries in {path}")
    _, det_conditions = max(nested_steps, key=lambda item: item[0])
    rows: dict[str, dict[str, float]] = {}
    for cond, val in det_conditions.items():
        if not isinstance(val, dict) or val.get("episodes", 0) <= 0:
            continue
        rows[cond] = {
            "frags": float(val["frags"]),
            "deaths": float(val["deaths"]),
            "frag_diff": float(val["frag_diff"]),
            "win_rate": float(val["win_rate"]),
        }
    if not rows:
        raise ValueError(f"No valid deterministic condition summaries in {path}")
    return rows


def load_duel_seed(path: Path) -> dict[str, dict[str, float]]:
    if path.suffix == ".md":
        return _parse_duel_md(path)
    return _parse_duel_summary_json(path)


def _parse_hns_md(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    text = path.read_text()
    out: dict[str, dict[str, dict[str, float]]] = {}
    for mode in ("deterministic", "stochastic"):
        blocks = [b for b in text.split("## checkpoint ") if f"({mode})" in b]
        if not blocks:
            continue
        block = blocks[-1].split("\n## ")[0]
        out[mode] = {}
        for line in block.splitlines():
            cells = [c.strip() for c in line.split("|")[1:-1]]
            if len(cells) > 5 and "=" in cells[5]:
                f = {k: float(v) for k, v in (kv.split("=") for kv in cells[5].split())}
                out[mode][cells[0]] = {
                    "kill": f.get("shooter_win", 0.0),
                    "pit": f.get("hider_suicide", 0.0),
                    "self_kill": f.get("hider_win", 0.0),
                    "timeout": f.get("hider_escape", 0.0),
                    "draw": f.get("draw", 0.0),
                    "survive": f.get("hider_win", 0.0) + f.get("hider_escape", 0.0),
                }
    if not out:
        raise ValueError(f"No Hide and Seek checkpoint tables in {path}")
    return out


def _parse_hns_summary_json(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    data = json.loads(path.read_text())
    table = data["table"]
    if not isinstance(table, dict) or not table:
        raise ValueError(f"Empty or invalid table in {path}")
    step_keys = [int(k) for k in table if str(k).isdigit()]
    if not step_keys:
        raise ValueError(f"No numeric checkpoint steps in {path}")
    latest = table[str(max(step_keys))]
    out: dict[str, dict[str, dict[str, float]]] = {}
    for mode in ("deterministic", "stochastic"):
        mode_table = latest.get(mode)
        if not isinstance(mode_table, dict):
            continue
        parsed: dict[str, dict[str, float]] = {}
        for cond, val in mode_table.items():
            if not isinstance(val, dict) or val.get("episodes", 0) <= 0:
                continue
            fracs = val.get("outcome_fractions", {})
            kill = float(fracs.get("shooter_win", 0.0))
            pit = float(fracs.get("hider_suicide", 0.0))
            self_kill = float(fracs.get("hider_win", 0.0))
            escape = float(fracs.get("hider_escape", 0.0))
            draw = float(fracs.get("draw", 0.0))
            survive = float(val.get("hider_survival_rate", self_kill + escape))
            parsed[cond] = {
                "kill": kill,
                "pit": pit,
                "self_kill": self_kill,
                "timeout": escape,
                "draw": draw,
                "survive": survive,
            }
        if parsed:
            out[mode] = parsed
    if not out:
        raise ValueError(f"No valid Hide and Seek summaries in {path}")
    return out


def load_hns_seed(path: Path) -> dict[str, dict[str, dict[str, float]]]:
    if path.suffix == ".md":
        return _parse_hns_md(path)
    return _parse_hns_summary_json(path)


def aggregate_duel(seed_paths: list[Path]) -> dict[str, dict[str, object]]:
    if not seed_paths:
        raise ValueError("duel_reports must not be empty")
    per_seed = [load_duel_seed(p) for p in seed_paths]
    conds = sorted(set.intersection(*(set(d) for d in per_seed)))
    if not conds:
        raise ValueError("No common Duel evaluation conditions across seeds")
    return {
        cond: {
            metric: mean_sem([d[cond][metric] for d in per_seed])
            for metric in ("frags", "deaths", "frag_diff", "win_rate")
        }
        for cond in conds
    }


def aggregate_hns(seed_paths: list[Path]) -> dict[str, dict[str, dict[str, object]]]:
    if not seed_paths:
        raise ValueError("hns_reports must not be empty")
    per_seed = [load_hns_seed(p) for p in seed_paths]
    # Mode-independent baselines (e.g. random_hider_vs_turret*) are logged under
    # whichever mode ran first; mirror between present modes so all seeds align.
    for d in per_seed:
        if "deterministic" in d and "stochastic" in d:
            det, sto = d["deterministic"], d["stochastic"]
            for cond, vals in sto.items():
                det.setdefault(cond, vals)
            for cond, vals in det.items():
                sto.setdefault(cond, vals)
    out: dict[str, dict[str, dict[str, object]]] = {}
    for mode in ("deterministic", "stochastic"):
        present = [d[mode] for d in per_seed if mode in d]
        if not present:
            continue
        conds = sorted(set.intersection(*(set(d) for d in present)))
        if not conds:
            raise ValueError(f"No common Hide and Seek {mode} conditions across seeds")
        out[mode] = {
            cond: {
                metric: mean_sem([d[cond][metric] for d in present])
                for metric in ("kill", "pit", "self_kill", "timeout", "survive")
            }
            for cond in conds
        }
    if not out:
        raise ValueError("No Hide and Seek evaluation modes found")
    return out


def _load_tag_episodes(eval_dir: Path, ablation: str) -> tuple[list[float], int]:
    candidates = sorted(
        eval_dir.glob(f"*_deterministic_{ablation}/episodes.jsonl"),
        key=lambda p: (_checkpoint_step(p), p.as_posix()),
    )
    if not candidates:
        candidate = eval_dir / f"{ablation}.jsonl"
        if candidate.is_file():
            candidates = [candidate]
    if not candidates:
        raise FileNotFoundError(f"Missing {ablation} episodes under {eval_dir}")
    rows = [json.loads(line) for line in candidates[-1].open() if line.strip()]
    valid_rows = [
        r
        for r in rows
        if r.get("valid", True)
        and not r.get("censored", False)
        and r.get("round_seconds") is not None
    ]
    if not valid_rows or len(valid_rows) != len(rows):
        invalid = len(rows) - len(valid_rows)
        raise ValueError(
            f"{candidates[-1]} contains {invalid} invalid/censored episodes "
            f"(total={len(rows)})"
        )
    times = [float(r["round_seconds"]) for r in valid_rows]
    captures = sum(1 for r in valid_rows if r.get("caught"))
    return times, captures


def aggregate_tag_audio(seed_dirs: list[Path]) -> dict[str, object]:
    if not seed_dirs:
        raise ValueError("Simple Tag Audio evaluation directories must not be empty")
    ablations = ("intact", "muted", "shuffled", "blind", "blind_muted")
    per_ablation: dict[str, dict[str, object]] = {}
    seed_means: dict[str, list[float]] = {a: [] for a in ablations}
    seed_capture_rates: dict[str, list[float]] = {a: [] for a in ablations}
    for d in seed_dirs:
        for a in ablations:
            times, captures = _load_tag_episodes(d, a)
            seed_means[a].append(float(np.mean(times)))
            seed_capture_rates[a].append(captures / len(times))
    for a in ablations:
        per_ablation[a] = {
            "round_seconds": mean_sem(seed_means[a]),
            "capture_rate": mean_sem(seed_capture_rates[a]),
        }
    paired = {
        "muted_minus_intact": mean_sem(
            [m - i for m, i in zip(seed_means["muted"], seed_means["intact"])]
        ),
        "shuffled_minus_muted": mean_sem(
            [s - m for s, m in zip(seed_means["shuffled"], seed_means["muted"])]
        ),
        "blind_minus_intact": mean_sem(
            [b - i for b, i in zip(seed_means["blind"], seed_means["intact"])]
        ),
        "blind_muted_minus_blind": mean_sem(
            [bm - b for bm, b in zip(seed_means["blind_muted"], seed_means["blind"])]
        ),
    }
    return {"ablations": per_ablation, "paired_deltas": paired}


def _optional_mean_sem(values: list[float | None]) -> dict[str, object]:
    present = [float(v) for v in values if v is not None]
    if not present:
        return {"mean": float("nan"), "sem": float("nan"), "n": 0, "per_seed": []}
    return mean_sem(present)


def aggregate_comm(
    summary_paths: list[Path], mode: str = "deterministic"
) -> dict[str, object]:
    if not summary_paths:
        raise ValueError("Communication summary paths must not be empty")
    selfplay: dict[str, dict[str, object]] = {}
    gen: dict[str, dict[str, object]] = {}
    crossplay: dict[str, object] = {}
    for summary_path in summary_paths:
        data = json.loads(summary_path.read_text())
        for run, conds in data.get("selfplay", {}).get(mode, {}).items():
            if run in selfplay:
                raise ValueError(
                    f"Duplicate communication run {run!r} in {summary_path}"
                )
            selfplay[run] = conds
        for run, variants in data.get("generalization", {}).get(mode, {}).items():
            if run in gen:
                raise ValueError(
                    f"Duplicate generalization run {run!r} in {summary_path}"
                )
            gen[run] = variants
        cp = data.get("crossplay", {}).get(mode, {})
        if cp:
            crossplay = cp
    run_names = sorted(selfplay)
    if not run_names:
        raise ValueError(f"No communication {mode} self-play runs found")
    conds = sorted(set.intersection(*(set(selfplay[r]) for r in run_names)))
    if not conds:
        raise ValueError("No common communication conditions across runs")
    cond_stats = {}
    for c in conds:
        cond_stats[c] = {
            "success": mean_sem(
                [float(selfplay[r][c]["task"]["success"]["rate"]) for r in run_names]
            ),
            "wrong": mean_sem(
                [
                    float(selfplay[r][c]["task"]["wrong_choice"]["rate"])
                    for r in run_names
                ]
            ),
            "timeout": mean_sem(
                [float(selfplay[r][c]["task"]["timeout"]["rate"]) for r in run_names]
            ),
            "mi_secret_msg": _optional_mean_sem(
                [
                    selfplay[r][c]["signalling"]["mi_secret_message_bits"]
                    for r in run_names
                ]
            ),
            "mi_slot_msg": _optional_mean_sem(
                [
                    selfplay[r][c]["signalling"]["mi_slot_message_bits"]
                    for r in run_names
                ]
            ),
        }
    gen_stats = {}
    if gen:
        gen_runs = sorted(gen)
        variants = sorted(set.intersection(*(set(gen[r]) for r in gen_runs)))
        for v in variants:
            gen_stats[v] = {
                "family": gen[gen_runs[0]][v]["family"],
                "success": mean_sem(
                    [
                        float(gen[r][v]["summary"]["task"]["success"]["rate"])
                        for r in gen_runs
                    ]
                ),
            }
    return {
        "runs": run_names,
        "selfplay": cond_stats,
        "generalization": gen_stats,
        "crossplay": crossplay,
    }


def main() -> int:
    results_dir = Path(sys.argv[1])
    manifest_path = results_dir / "5seed" / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"Missing {manifest_path}; populate 5-seed evaluation outputs first."
        )
    manifest = json.loads(manifest_path.read_text())

    def resolve(rel: str) -> Path:
        p = Path(rel)
        return p if p.is_absolute() else results_dir / p

    summary: dict[str, object] = {"runs": manifest.get("runs", {})}
    if "duel_reports" in manifest:
        summary["duel"] = aggregate_duel([resolve(p) for p in manifest["duel_reports"]])
    if "hns_reports" in manifest:
        summary["hns"] = aggregate_hns([resolve(p) for p in manifest["hns_reports"]])
    if "tag_audio_ablation_dirs" in manifest:
        summary["tag_audio"] = aggregate_tag_audio(
            [resolve(p) for p in manifest["tag_audio_ablation_dirs"]]
        )
    if "tag_audio_heldout_690_dirs" in manifest:
        summary["tag_audio_heldout_690"] = aggregate_tag_audio(
            [resolve(p) for p in manifest["tag_audio_heldout_690_dirs"]]
        )
    if "tag_audio_heldout_1380_dirs" in manifest:
        summary["tag_audio_heldout_1380"] = aggregate_tag_audio(
            [resolve(p) for p in manifest["tag_audio_heldout_1380_dirs"]]
        )
    if "comm_chat_summaries" in manifest:
        summary["comm_chat"] = aggregate_comm(
            [resolve(p) for p in manifest["comm_chat_summaries"]]
        )
    elif "comm_chat_summary" in manifest:
        summary["comm_chat"] = aggregate_comm([resolve(manifest["comm_chat_summary"])])
    if "comm_nochat_summaries" in manifest:
        summary["comm_nochat"] = aggregate_comm(
            [resolve(p) for p in manifest["comm_nochat_summaries"]]
        )
    elif "comm_nochat_summary" in manifest:
        summary["comm_nochat"] = aggregate_comm(
            [resolve(manifest["comm_nochat_summary"])]
        )

    out_path = results_dir / "multiagent_5seed_summary.json"
    out_path.write_text(json.dumps(summary, indent=2, sort_keys=True))
    print(f"wrote {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
