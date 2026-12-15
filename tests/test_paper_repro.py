"""Boundary and integrity checks for paper_repro/."""

import ast
import json
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_REPRO_DIR = REPO_ROOT / "paper_repro"
PETTINGZOO_DIR = REPO_ROOT / "pettingzoo_wrapper"
MOVED_EVAL_MODULES = frozenset(
    {
        "duel_validity_eval",
        "hide_and_seek_validity",
        "eval_utils",
        "simple_communication_eval",
    }
)
PERSONAL_PATH_RE = re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")


def _iter_python_files(root: Path):
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def test_pettingzoo_wrapper_does_not_import_paper_repro_or_moved_evals():
    """Library code must stay independent of paper reproduction scripts."""
    for path in _iter_python_files(PETTINGZOO_DIR):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(
                        "paper_repro"
                    ), f"{path} imports {alias.name}"
                    assert (
                        alias.name.rsplit(".", 1)[-1] not in MOVED_EVAL_MODULES
                    ), f"{path} imports moved eval module {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(
                    "paper_repro"
                ), f"{path} imports from {node.module}"
                assert (
                    node.module.rsplit(".", 1)[-1] not in MOVED_EVAL_MODULES
                ), f"{path} imports from moved eval module {node.module}"


def test_paper_repro_hygiene_no_wads_stale_imports_or_personal_paths():
    """All paper_repro modules parse cleanly with no WAD bloat, stale imports, or user paths."""
    assert not list(
        PAPER_REPRO_DIR.rglob("*.wad")
    ), "Pre-baked WAD files must not be stored in paper_repro/"
    files = _iter_python_files(PAPER_REPRO_DIR)
    assert files, "paper_repro/ should contain Python modules"
    for path in files:
        source = path.read_text(encoding="utf-8")
        tree = ast.parse(source, filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert not alias.name.startswith(
                        ("scripts.", "hpc.")
                    ), f"{path} has stale import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert not node.module.startswith(
                    ("scripts", "hpc")
                ), f"{path} has stale import from {node.module}"
        assert not PERSONAL_PATH_RE.search(
            source
        ), f"Hardcoded user home path found in {path}"


@pytest.mark.parametrize(
    "scenario",
    [
        "multi_duel",
        "multi_duel_hide_and_seek",
        "simple_tag",
        "simple_tag_audio",
        "health_gathering_multi_agent",
        "simple_communication",
        "simple_no_communication",
    ],
)
def test_train_script_dry_run(scenario):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available on this platform")
    script = PAPER_REPRO_DIR / "train.sh"
    if os.name != "nt":
        assert os.access(script, os.X_OK), "paper_repro/train.sh must be executable"
    env = dict(os.environ, DRY_RUN="1", SEEDS="42 43")
    result = subprocess.run(
        [bash, str(script), scenario],
        cwd=REPO_ROOT,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr
    assert f"--scenario {scenario}" in result.stdout
    assert "--seed 42" in result.stdout
    assert "--seed 43" in result.stdout
    if scenario == "health_gathering_multi_agent":
        assert "--continuous_actions" in result.stdout


def test_aggregate_and_plot_roundtrip_from_evaluator_json(tmp_path, monkeypatch):
    """Evaluator nested JSON summaries round-trip through 5-seed aggregation and plotting."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    monkeypatch.syspath_prepend(str(REPO_ROOT))

    from paper_repro import aggregate_multiagent_5seed as agg
    from paper_repro import plot_multiagent_results as plotter

    results = tmp_path / "results"
    (results / "5seed").mkdir(parents=True)

    duel_paths, hns_paths, tag_dirs = [], [], []
    duel_runs, hns_runs, tag_runs, audio_runs, chat_runs, nochat_runs = (
        [],
        [],
        [],
        [],
        [],
        [],
    )
    comm_chat_sp, comm_nochat_sp = {}, {}

    for i, seed in enumerate((42, 43)):
        duel_runs.append(f"duel_s{seed}")
        hns_runs.append(f"hns_s{seed}")
        tag_runs.append(f"tag_s{seed}")
        audio_runs.append(f"audio_s{seed}")
        chat_runs.append(f"chat_s{seed}")
        nochat_runs.append(f"nochat_s{seed}")

        duel_json = results / f"duel_s{seed}.json"
        duel_conds = {
            c: {
                "episodes": 200,
                "frags": 8.0 + i,
                "deaths": 3.0,
                "frag_diff": 5.0 + i,
                "win_rate": 0.95,
            }
            for c in (
                "bot_easy",
                "bot_medium",
                "bot_hard",
                "self",
                "random",
                "random[frozen]",
            )
        }
        duel_json.write_text(
            json.dumps(
                {
                    "table": {
                        "500000": {"deterministic": duel_conds},
                        "2500000": {"deterministic": duel_conds},
                    }
                }
            )
        )
        duel_paths.append(duel_json.name)

        hns_json = results / f"hns_s{seed}.json"
        hns_conds = {
            c: {
                "episodes": 200,
                "outcome_fractions": {
                    "shooter_win": 0.6 + 0.05 * i,
                    "hider_suicide": 0.2,
                    "hider_escape": 0.15,
                    "draw": 0.05,
                },
                "hider_survival_rate": 0.15,
            }
            for c in (
                "shooter_vs_random_hider",
                "shooter[frozen]_vs_random_hider",
                "hider_vs_turret0",
                "hider_vs_turret4",
                "hider_vs_turret8",
                "random_hider_vs_turret0",
                "random_hider_vs_turret4",
                "random_hider_vs_turret8",
            )
        }
        hns_json.write_text(
            json.dumps({"table": {"5000000": {"deterministic": hns_conds}}})
        )
        hns_paths.append(hns_json.name)

        tag_dir = results / f"tag_s{seed}"
        for abl in ("intact", "muted", "shuffled", "blind", "blind_muted"):
            # Include both checkpoint_819200 and checkpoint_1001472 to verify numeric sort.
            old_dir = tag_dir / f"checkpoint_819200_deterministic_{abl}"
            new_dir = tag_dir / f"checkpoint_1001472_deterministic_{abl}"
            old_dir.mkdir(parents=True)
            new_dir.mkdir(parents=True)
            (old_dir / "episodes.jsonl").write_text(
                json.dumps({"valid": True, "caught": False, "round_seconds": 99.0})
                + "\n"
            )
            (new_dir / "episodes.jsonl").write_text(
                json.dumps({"valid": True, "caught": True, "round_seconds": 5.0 + i})
                + "\n"
            )
        tag_dirs.append(tag_dir.name)

        comm_conds = {
            c: {
                "task": {
                    "success": {"rate": 1.0 if c == "natural" else 0.5},
                    "wrong_choice": {"rate": 0.0},
                    "timeout": {"rate": 0.0},
                },
                "signalling": {
                    "mi_secret_message_bits": 0.0,
                    "mi_slot_message_bits": 1.0,
                },
            }
            for c in ("natural", "blocked", "silence", "swap", "random", "random_mover")
        }
        comm_chat_sp[f"chat_s{seed}"] = comm_conds
        comm_nochat_sp[f"nochat_s{seed}"] = comm_conds

    (results / "comm_chat.json").write_text(
        json.dumps({"selfplay": {"deterministic": comm_chat_sp}})
    )
    (results / "comm_nochat.json").write_text(
        json.dumps({"selfplay": {"deterministic": comm_nochat_sp}})
    )
    (results / "5seed" / "manifest.json").write_text(
        json.dumps(
            {
                "runs": {
                    "duel": duel_runs,
                    "hns": hns_runs,
                    "tag_64": tag_runs,
                    "audio_separate": audio_runs,
                    "chat": chat_runs,
                    "nochat": nochat_runs,
                },
                "duel_reports": duel_paths,
                "hns_reports": hns_paths,
                "tag_audio_ablation_dirs": tag_dirs,
                "comm_chat_summaries": ["comm_chat.json"],
                "comm_nochat_summaries": ["comm_nochat.json"],
            }
        )
    )

    csv_lines = ["run,step,metric,value"]
    for rid in duel_runs:
        for step in (0, 1250000, 2500000):
            for tier in ("easy", "medium", "hard"):
                csv_lines.append(f"{rid},{step},eval/bot/{tier}/frag_diff_mean,5.0")
    for rid in hns_runs:
        for step in (0, 2500000, 5000000):
            for m in (
                "shooter_success_rate",
                "hider_success_rate",
                "hider_suicide_rate",
            ):
                csv_lines.append(f"{rid},{step},eval/hide_and_seek/{m},0.3")
    for rid in tag_runs + audio_runs:
        for step in (0, 500000, 921600):
            csv_lines.append(f"{rid},{step},eval/tag/round_seconds,10.0")
    for rid in chat_runs + nochat_runs:
        for step in (0, 500000, 921600):
            csv_lines.append(f"{rid},{step},eval/communication/success,0.8")
    (results / "training_metrics.csv").write_text("\n".join(csv_lines) + "\n")

    old_argv = sys.argv
    try:
        sys.argv = ["aggregate_multiagent_5seed.py", str(results)]
        assert agg.main() == 0
        summary = json.loads((results / "multiagent_5seed_summary.json").read_text())
        # Verify numeric checkpoint sorting picked 1001472 (5.5s) over 819200 (99.0s).
        assert summary["tag_audio"]["ablations"]["intact"]["round_seconds"][
            "mean"
        ] == pytest.approx(5.5)
        # Verify HnS survive excludes draws (0.15, not 0.20).
        assert summary["hns"]["deterministic"]["hider_vs_turret0"]["survive"][
            "mean"
        ] == pytest.approx(0.15)

        figures = tmp_path / "figures"
        sys.argv = ["plot_multiagent_results.py", str(results), str(figures)]
        plotter.main()
        assert (figures / "duel" / "results_row.pdf").is_file()
        assert (figures / "tag" / "results.pdf").is_file()
        assert (figures / "communication" / "results.pdf").is_file()
    finally:
        sys.argv = old_argv


def test_aggregate_tag_audio_rejects_censored_episodes(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from paper_repro.aggregate_multiagent_5seed import aggregate_tag_audio

    seed_dir = tmp_path / "seed42"
    for abl in ("intact", "muted", "shuffled", "blind", "blind_muted"):
        d = seed_dir / f"checkpoint_614400_deterministic_{abl}"
        d.mkdir(parents=True)
        (d / "episodes.jsonl").write_text(
            json.dumps({"valid": False, "censored": True, "round_seconds": 1.0}) + "\n"
        )
    with pytest.raises(ValueError, match="invalid/censored"):
        aggregate_tag_audio([seed_dir])
