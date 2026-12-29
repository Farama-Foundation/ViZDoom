"""Boundary, contract, and round-trip checks for experiments/."""

import ast
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from gymnasium import spaces

from vizdoom import Button


REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_REPRO_DIR = REPO_ROOT / "experiments"
PETTINGZOO_DIR = REPO_ROOT / "pettingzoo_wrapper"
EXAMPLES_DIR = REPO_ROOT / "examples" / "python"
MOVED_EVAL_MODULES = frozenset(
    {
        "audio_visual_models",
        "bot_eval_callback",
        "bot_eval_duel",
        "bot_eval_policy",
        "bot_eval_types",
        "communication_diagnostics",
        "duel_validity_eval",
        "eval_utils",
        "factorized_policy",
        "hide_and_seek_metrics",
        "hide_and_seek_validity",
        "human_policy_duel",
        "oracle_base",
        "oracle_health_gathering",
        "rollout_worker",
        "simple_communication_eval",
        "streaming_evaluation",
        "text_visual_models",
        "video_recorder",
    }
)
FORBIDDEN_CORE_DEPS = frozenset(
    {
        "benchmarl",
        "cv2",
        "imageio",
        "matplotlib",
        "PIL",
        "tensordict",
        "torch",
        "torchrl",
        "wandb",
    }
)
PERSONAL_PATH_RE = re.compile(r"/(?:home|Users)/[A-Za-z0-9._-]+/")

# Exact Appendix Table (tab:ma_hparams) expectations for experiments/train.sh.
PAPER_HPARAMS = {
    "multi_duel": {
        "algo": "ippo",
        "num_agents": "2",
        "num_envs": "64",
        "total_steps": "2500000",
        "frame_stack": "4",
        "num_minibatches": "4",
        "gamma": "0.99",
        "evaluation_episodes": "20",
        "evaluation_interval_iters": "25",
    },
    "multi_duel_hide_and_seek": {
        "algo": "ippo",
        "num_agents": "2",
        "num_envs": "64",
        "total_steps": "5000000",
        "frame_stack": "4",
        "num_minibatches": "4",
        "gamma": "0.99",
        "evaluation_episodes": "20",
        "evaluation_interval_iters": "25",
    },
    "simple_tag": {
        "algo": "ippo",
        "num_agents": "4",
        "num_envs": "64",
        "total_steps": "1000000",
        "frame_stack": "4",
        "num_minibatches": "16",
        "gamma": "0.999",
        "evaluation_episodes": "5",
        "evaluation_interval_iters": "50",
    },
    "simple_tag_audio": {
        "algo": "ippo",
        "num_agents": "4",
        "num_envs": "32",
        "total_steps": "1000000",
        "frame_stack": "4",
        "num_minibatches": "16",
        "gamma": "0.999",
        "evaluation_episodes": "20",
        "evaluation_interval_iters": "50",
        "checkpoint_every": "100",
    },
    "health_gathering_multi_agent": {
        "algo": "ippo",
        "num_agents": "4",
        "num_envs": "128",
        "total_steps": "1000000",
        "frame_stack": "1",
        "num_minibatches": "4",
        "gamma": "0.99",
        "evaluation_episodes": "20",
        "evaluation_interval_iters": "25",
    },
    "simple_communication": {
        "algo": "mappo",
        "num_agents": "2",
        "num_envs": "64",
        "total_steps": "1000000",
        "frame_stack": "4",
        "num_minibatches": "16",
        "gamma": "0.999",
        "evaluation_episodes": "5",
        "evaluation_interval_iters": "50",
    },
    "simple_no_communication": {
        "algo": "mappo",
        "num_agents": "2",
        "num_envs": "64",
        "total_steps": "1000000",
        "frame_stack": "4",
        "num_minibatches": "16",
        "gamma": "0.999",
        "evaluation_episodes": "5",
        "evaluation_interval_iters": "50",
    },
}


def _iter_python_files(root: Path):
    return sorted(p for p in root.rglob("*.py") if "__pycache__" not in p.parts)


def _known_training_flags() -> set[str]:
    """Extract all --flag names accepted by experiments/pettingzoo_learning.py."""
    source = (REPO_ROOT / "experiments/pettingzoo_learning.py").read_text(
        encoding="utf-8"
    )
    tree = ast.parse(source)
    flags: set[str] = set()
    for node in ast.walk(tree):
        if (
            isinstance(node, ast.Call)
            and isinstance(node.func, ast.Attribute)
            and node.func.attr == "add_argument"
        ):
            is_bool_opt = any(
                kw.arg == "action"
                and isinstance(kw.value, ast.Name)
                and kw.value.id == "BooleanOptionalAction"
                for kw in node.keywords
            )
            for arg in node.args:
                if isinstance(arg, ast.Constant) and isinstance(arg.value, str):
                    if arg.value.startswith("--"):
                        flags.add(arg.value)
                        if is_bool_opt:
                            flags.add("--no-" + arg.value[2:])
    return flags


def test_pettingzoo_wrapper_does_not_import_experiments_or_moved_evals():
    """Core wrapper must stay independent of paper code, moved modules, and heavy ML deps."""
    for path in _iter_python_files(PETTINGZOO_DIR):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    leaf = alias.name.rsplit(".", 1)[-1]
                    assert top != "experiments", f"{path} imports {alias.name}"
                    assert (
                        top not in FORBIDDEN_CORE_DEPS
                    ), f"{path} imports heavy dep {alias.name}"
                    assert (
                        leaf not in MOVED_EVAL_MODULES
                    ), f"{path} imports moved module {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.module:
                    top = node.module.split(".", 1)[0]
                    leaf = node.module.rsplit(".", 1)[-1]
                    assert top != "experiments", f"{path} imports from {node.module}"
                    assert (
                        top not in FORBIDDEN_CORE_DEPS
                    ), f"{path} imports heavy dep from {node.module}"
                    assert (
                        leaf not in MOVED_EVAL_MODULES
                    ), f"{path} imports from moved module {node.module}"
                for alias in node.names:
                    assert (
                        alias.name not in MOVED_EVAL_MODULES
                    ), f"{path} imports moved module {alias.name}"


def test_examples_and_experiments_import_hygiene():
    """Examples must not import experiments or bare pettingzoo_wrapper; experiments uses vizdoom.pettingzoo_wrapper."""
    for path in _iter_python_files(EXAMPLES_DIR):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top != "experiments", f"{path} imports {alias.name}"
                    assert (
                        top != "pettingzoo_wrapper"
                    ), f"{path} uses bare import {alias.name}; use vizdoom.pettingzoo_wrapper"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                assert top != "experiments", f"{path} imports from {node.module}"
                assert (
                    top != "pettingzoo_wrapper"
                ), f"{path} uses bare import {node.module}; use vizdoom.pettingzoo_wrapper"

    for path in _iter_python_files(PAPER_REPRO_DIR):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert (
                        alias.name.split(".", 1)[0] != "pettingzoo_wrapper"
                    ), f"{path} uses bare import {alias.name}"
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert (
                    node.module.split(".", 1)[0] != "pettingzoo_wrapper"
                ), f"{path} uses bare import {node.module}"


def test_experiments_hygiene_no_wads_stale_imports_or_personal_paths():
    """All experiments modules parse cleanly with no WAD bloat, stale imports, or user paths."""
    assert not list(
        PAPER_REPRO_DIR.rglob("*.wad")
    ), "Pre-baked WAD files must not be stored in experiments/"
    files = _iter_python_files(PAPER_REPRO_DIR)
    assert files, "experiments/ should contain Python modules"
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


@pytest.mark.parametrize("scenario", sorted(PAPER_HPARAMS))
def test_train_script_matches_paper_table_and_cli_flags(scenario):
    bash = shutil.which("bash")
    if bash is None:
        pytest.skip("bash not available on this platform")
    script = PAPER_REPRO_DIR / "train.sh"
    if os.name != "nt":
        assert os.access(script, os.X_OK), "experiments/train.sh must be executable"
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
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert len(lines) == 2

    known_flags = _known_training_flags()
    expected = PAPER_HPARAMS[scenario]
    for seed, line in zip(("42", "43"), lines):
        tokens = shlex.split(line)
        assert "-m" in tokens and "experiments.pettingzoo_learning" in tokens
        parsed: dict[str, str | bool] = {}
        i = 0
        while i < len(tokens):
            tok = tokens[i]
            if tok.startswith("--"):
                assert tok in known_flags, f"Unknown training flag {tok} for {scenario}"
                if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
                    parsed[tok[2:]] = tokens[i + 1]
                    i += 2
                else:
                    parsed[tok[2:]] = True
                    i += 1
            else:
                i += 1
        assert parsed["scenario"] == scenario
        assert parsed["seed"] == seed
        for key, want in expected.items():
            assert (
                parsed.get(key) == want
            ), f"{scenario}: {key}={parsed.get(key)} != {want}"
        if scenario == "health_gathering_multi_agent":
            assert parsed.get("continuous_actions") is True
        if scenario in ("multi_duel_hide_and_seek", "simple_tag", "simple_tag_audio"):
            assert parsed.get("no-share_policy_params") is True
            assert parsed.get("no-share_critic_params") is True


def test_hide_and_seek_wad_reproduces_lumps(monkeypatch):
    """WAD builder reproduces committed TEXTMAP, DECORATE, and SCRIPTS lumps without acc."""
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from experiments.wad import build_multi_duel_hide_and_seek_wad as builder

    src_lumps = dict(builder.read_lumps(builder.SOURCE_WAD))
    tgt_lumps = dict(builder.read_lumps(builder.TARGET_WAD))
    header, blocks = builder.parse_textmap(src_lumps["TEXTMAP"].decode("utf-8"))
    builder.edit_geometry(blocks)
    rebuilt_textmap = builder.render_textmap(header, blocks)
    assert rebuilt_textmap.encode("utf-8") == tgt_lumps["TEXTMAP"]
    assert builder.DECORATE == tgt_lumps["DECORATE"]
    assert builder.ACS_SOURCE.read_bytes() == tgt_lumps["SCRIPTS"]


def test_evaluator_cli_defaults_and_failure_contracts(monkeypatch):
    """Paper defaults are encoded in CLI parsers and failure conditions return non-zero."""
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from experiments import duel_validity_eval as duel_eval
    from experiments import evaluate_simple_tag_audio as tag_eval

    duel_args = duel_eval.build_parser().parse_args(["dummy_exp"])
    assert duel_args.episodes == 200
    assert duel_args.every == 0
    assert duel_args.last == 1
    assert duel_args.modes == ["deterministic"]
    with pytest.raises(SystemExit):
        duel_eval.build_parser().parse_args(["dummy_exp", "--device", "cuda"])

    good = {
        "completed": 10,
        "invalid": 0,
        "censored": 0,
        "audio_active_steps": 42,
    }
    assert not tag_eval.has_eval_failure([good])
    assert tag_eval.has_eval_failure([{**good, "audio_active_steps": 0}])
    assert tag_eval.has_eval_failure([{**good, "invalid": 1}])
    assert tag_eval.has_eval_failure([{**good, "censored": 1}])


def test_communication_evaluator_cli_defaults(monkeypatch):
    """Communication evaluator CLI defaults match the paper protocol."""
    pytest.importorskip("torch")
    pytest.importorskip("torchrl")
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from experiments import simple_communication_eval as comm_eval

    comm_args = comm_eval.build_parser().parse_args(["exp", "--output-dir", "out"])
    assert comm_args.episodes == 200
    assert comm_args.calibration_episodes == 100
    assert comm_args.modes == ["deterministic"]


@pytest.mark.parametrize(
    "script_name",
    [
        "evaluate_oracle.py",
        "play_against_policy.py",
        "evaluate_simple_tag_audio.py",
        "run_simple_tag_audio_eval.py",
        "build_simple_tag_audio_heldout.py",
        "check_simple_tag_env.py",
        "export_wandb_offline_metrics.py",
        "capture_multiagent_scenario.py",
    ],
)
def test_direct_script_cli_help_runs_cleanly(script_name):
    """Scripts documented as `python experiments/<file>.py` work without -m."""
    if script_name == "export_wandb_offline_metrics.py":
        pytest.importorskip("wandb")
    result = subprocess.run(
        [sys.executable, str(PAPER_REPRO_DIR / script_name), "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_markdown_parsers_match_paper_semantics(tmp_path, monkeypatch):
    """Legacy Markdown report parsers remain tested and exclude draws from HnS survival."""
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from experiments.aggregate_multiagent_5seed import load_duel_seed, load_hns_seed

    duel_md = tmp_path / "duel.md"
    duel_md.write_text(
        "## checkpoint 2500608 (deterministic)\n\n"
        "| opponent | n | frags | deaths | frag diff (±sem) | 95% CI | win |\n"
        "|---|---|---|---|---|---|---|\n"
        "| bot_easy | 200 | 10.5 | 3.2 | 7.90 ± 0.15 | [7.6, 8.2] | 0.98 |\n"
    )
    parsed_duel = load_duel_seed(duel_md)
    assert parsed_duel["bot_easy"]["frag_diff"] == pytest.approx(7.90)
    assert parsed_duel["bot_easy"]["win_rate"] == pytest.approx(0.98)

    hns_md = tmp_path / "hns.md"
    hns_md.write_text(
        "## checkpoint 5000000 (deterministic)\n\n"
        "| condition | n | shooter win | 95% CI | hider survival | outcomes |\n"
        "|---|---|---|---|---|---|\n"
        "| shooter_vs_random_hider | 200 | 0.60 | [0.5, 0.7] | 0.35 | "
        "shooter_win=0.60 hider_win=0.10 hider_escape=0.25 draw=0.05 |\n"
    )
    parsed_hns = load_hns_seed(hns_md)
    row = parsed_hns["deterministic"]["shooter_vs_random_hider"]
    assert row["kill"] == pytest.approx(0.60)
    assert row["survive"] == pytest.approx(0.35)


def test_aggregate_and_plot_roundtrip_from_evaluator_json(tmp_path, monkeypatch):
    """Evaluator nested JSON summaries round-trip through 5-seed aggregation and plotting."""
    matplotlib = pytest.importorskip("matplotlib")
    matplotlib.use("Agg")
    monkeypatch.syspath_prepend(str(REPO_ROOT))

    from experiments import aggregate_multiagent_5seed as agg
    from experiments import plot_multiagent_results as plotter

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
            old_dir = tag_dir / f"checkpoint_819200_deterministic_{abl}"
            new_dir = tag_dir / f"checkpoint_1001472_deterministic_{abl}"
            old_dir.mkdir(parents=True)
            new_dir.mkdir(parents=True)
            (old_dir / "episodes.jsonl").write_text(
                json.dumps({"valid": True, "caught": False, "round_seconds": 99.0})
                + "\n"
            )
            val = 8.5 + i if abl == "shuffled" else 5.0 + i
            (new_dir / "episodes.jsonl").write_text(
                json.dumps({"valid": True, "caught": True, "round_seconds": val}) + "\n"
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
        assert summary["tag_audio"]["ablations"]["intact"]["round_seconds"][
            "mean"
        ] == pytest.approx(5.5)
        assert summary["tag_audio"]["paired_deltas"]["shuffled_minus_intact"][
            "mean"
        ] == pytest.approx(3.5)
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
    from experiments.aggregate_multiagent_5seed import aggregate_tag_audio

    seed_dir = tmp_path / "seed42"
    for abl in ("intact", "muted", "shuffled", "blind", "blind_muted"):
        d = seed_dir / f"checkpoint_614400_deterministic_{abl}"
        d.mkdir(parents=True)
        (d / "episodes.jsonl").write_text(
            json.dumps({"valid": False, "censored": True, "round_seconds": 1.0}) + "\n"
        )
    with pytest.raises(ValueError, match="invalid/censored"):
        aggregate_tag_audio([seed_dir])


def test_bot_eval_defaults_schedule_and_profile_path(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from experiments.marl.bot_eval_duel import resolve_profile_path
    from experiments.marl.bot_eval_types import (
        TRAINING_RESPAWN_DELAY,
        BotEvalConfig,
        EpisodeResult,
        build_seed_schedule,
        summarize_tier,
    )
    from vizdoom.pettingzoo_wrapper.core.base_env import DEFAULT_RESPAWN_DELAY

    config = BotEvalConfig()
    assert config.scenario is None
    assert config.respawn_delay == TRAINING_RESPAWN_DELAY == DEFAULT_RESPAWN_DELAY
    assert TRAINING_RESPAWN_DELAY >= 1
    assert resolve_profile_path().is_file()

    schedule = build_seed_schedule(7, tiers=("easy",), screening_attempts=2)
    assert schedule == build_seed_schedule(7, tiers=("easy",), screening_attempts=2)
    metrics = {
        "learner_deaths": 0,
        "learner_damage_made": 10,
        "learner_damage_taken": 10,
    }
    results = [
        EpisodeResult(
            seed,
            "easy",
            True,
            learner_frags=learner_frags,
            bot_frags=bot_frags,
            outcome=outcome,
            **metrics,
        )
        for seed, learner_frags, bot_frags, outcome in (
            (1, 3, 1, "win"),
            (2, 1, 1, "tie"),
        )
    ]
    summary = summarize_tier("easy", results, bootstrap_seed=7, bootstrap_samples=20)
    assert summary.frag_diff_mean == 1.0
    assert summary.win_rate == summary.tie_rate == 0.5


def test_human_policy_duel_metrics_and_controls(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from experiments.marl.bot_eval_types import EpisodeResult
    from experiments.marl.human_policy_duel import (
        HUMAN_BUTTONS,
        HUMAN_CONTROL_ARGS,
        HUMAN_CONTROL_COMMANDS,
        _configure_human_controls,
        player_frags,
        summary_payload,
    )

    server_state = SimpleNamespace(
        players_names=("Policy", "Human", "Disconnected"),
        players_frags=(3, 5, 99),
        players_in_game=(True, True, False),
    )
    assert player_frags(server_state) == {"Policy": 3, "Human": 5}

    result = EpisodeResult(
        seed=42,
        tier="policy",
        valid=True,
        learner_frags=5,
        bot_frags=3,
        learner_deaths=2,
        learner_damage_made=100.0,
        learner_damage_taken=50.0,
        outcome="win",
    )
    summary = summary_payload([result], bootstrap_seed=42)
    assert summary["win_rate"] == 1.0
    assert summary["human_frags_mean"] == 5.0
    assert summary["policy_frags_mean"] == 3.0

    game = Mock()
    _configure_human_controls(game)
    game.set_available_buttons.assert_called_once_with(list(HUMAN_BUTTONS))
    game.add_game_args.assert_called_once_with(HUMAN_CONTROL_ARGS)
    for command in (
        "use_mouse 1",
        "mouse_capturemode 2",
        "m_yaw 1",
        "m_pitch 1",
        "freelook 1",
    ):
        assert command in HUMAN_CONTROL_COMMANDS
        assert f"+{command}" in HUMAN_CONTROL_ARGS


def test_oracle_packs_buttons_into_discrete_bitmask(monkeypatch):
    import numpy as np

    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from experiments.marl.oracle_base import BaseOracle
    from experiments.marl.oracle_health_gathering import HealthGatheringOracle
    from vizdoom import Button

    assert BaseOracle.to_discrete(np.asarray([0.0, 0.0, 0.0])) == 0
    assert BaseOracle.to_discrete(np.asarray([1.0, 0.0, 1.0])) == 5
    assert BaseOracle.to_discrete(np.asarray([1.0, 1.0, 1.0])) == 7

    buttons = [Button.TURN_LEFT, Button.TURN_RIGHT, Button.MOVE_FORWARD]
    agents = ["agent_0", "agent_1"]
    assert HealthGatheringOracle(buttons=buttons, agents=agents).discrete
    assert not HealthGatheringOracle(
        buttons=buttons, agents=agents, discrete=False
    ).discrete


def test_compat_unpickler_remaps_legacy_paths_and_aliases(monkeypatch):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from experiments.marl.bot_eval_policy import (
        _normalize_loaded_task,
        _remap_legacy_class,
    )

    assert _remap_legacy_class(
        "pettingzoo_wrapper.bot_eval_types", "BotEvalConfig"
    ) == (
        "experiments.marl.bot_eval_types",
        "BotEvalConfig",
    )
    assert _remap_legacy_class(
        "vizdoom.pettingzoo_wrapper.audio_visual_models", "AudioVisualCnnConfig"
    ) == ("experiments.marl.audio_visual_models", "AudioVisualCnnConfig")
    assert _remap_legacy_class(
        "examples.python.pettingzoo_learning", "VizdoomTask"
    ) == (
        "experiments.marl.training",
        "VizdoomTask",
    )
    assert _remap_legacy_class("__main__", "ByteObsCnnConfig") == (
        "experiments.marl.training",
        "ByteObsCnnConfig",
    )
    assert _remap_legacy_class("paper_repro.marl.training", "VizdoomTask") == (
        "experiments.marl.training",
        "VizdoomTask",
    )
    assert _remap_legacy_class("__main__", "UnrelatedClass") == (
        "__main__",
        "UnrelatedClass",
    )

    task = SimpleNamespace(name="simple_communication_mobile")
    cfg = _normalize_loaded_task(
        task, {"scenario": "simple_communication_mobile", "sampling_device": "cuda"}
    )
    assert cfg["scenario"] == "simple_no_communication"
    assert cfg["_source_scenario"] == "simple_communication_mobile"
    assert cfg["sampling_device"] == "cpu"
    assert task.name == "simple_no_communication"
    assert task._next_env_instance_index == 0


def test_evaluate_simple_tag_audio_load_bundle_with_torchrl_specs(monkeypatch):
    torch = pytest.importorskip("torch")
    torchrl_data = pytest.importorskip("torchrl.data")
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from experiments import evaluate_simple_tag_audio as tag_eval
    from vizdoom import Button

    for spec, expected_continuous in (
        (torchrl_data.Categorical(6), False),
        (
            torchrl_data.Bounded(low=0.0, high=1.0, shape=(6,), dtype=torch.float32),
            True,
        ),
    ):
        fake_exp = SimpleNamespace(
            task=SimpleNamespace(
                config={"scenario": "simple_tag_audio"},
                action_buttons=(Button.MOVE_FORWARD,),
                action_spec=lambda _env, _s=spec: {("agents", "action"): _s},
            ),
            test_env=None,
            group_map={"agents": ["agent_0", "agent_1", "agent_2", "agent_3"]},
            policy=torch.nn.Linear(1, 1),
        )
        monkeypatch.setattr(
            "experiments.marl.bot_eval_policy.load_bot_eval_experiment",
            lambda _ckpt, _e=fake_exp: _e,
        )
        bundle = tag_eval.load_bundle("dummy.pt", device="cpu")
        assert bundle["continuous"] is expected_continuous


@pytest.mark.parametrize(
    "args, required_modules",
    [
        (
            ["-m", "experiments.pettingzoo_learning"],
            ["torch", "torchrl", "benchmarl"],
        ),
        (["-m", "experiments.duel_validity_eval"], []),
        (["-m", "experiments.simple_communication_eval"], ["torch", "torchrl"]),
        (["examples/python/multi-agent/pettingzoo_instance.py"], []),
        (["examples/python/multi-agent/pettingzoo_learning.py"], ["torch"]),
        (
            ["examples/python/multi-agent/pettingzoo_learning_benchmarl.py"],
            ["torch", "torchrl", "benchmarl", "hydra"],
        ),
    ],
)
def test_module_and_example_cli_help_runs_cleanly(args, required_modules):
    for module in required_modules:
        pytest.importorskip(module)
    result = subprocess.run(
        [sys.executable, *args, "--help"],
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_pytorch_example_compute_gae_stops_bootstrap_at_done(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(REPO_ROOT / "examples/python/multi-agent"))
    import pettingzoo_learning as pz_example

    rewards = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    values = torch.tensor([[0.5, 0.5], [0.5, 0.5]])
    dones = torch.tensor([[0.0, 0.0], [1.0, 1.0]])
    nonzero_black_value = torch.tensor([999.0, 999.0])
    adv, ret = pz_example.compute_gae(
        rewards, values, dones, nonzero_black_value, gamma=0.99, gae_lambda=0.95
    )
    assert torch.allclose(ret[1], rewards[1])
    assert torch.isfinite(adv).all()


@pytest.mark.parametrize(
    "algo_name,expected_cls",
    [
        ("ippo", "IppoConfig"),
        ("mappo", "MappoConfig"),
        ("vdn", "VdnConfig"),
        ("qmix", "QmixConfig"),
        ("masac", "MasacConfig"),
    ],
)
def test_benchmarl_hydra_example_composes_algorithms(
    monkeypatch, algo_name, expected_cls
):
    pytest.importorskip("benchmarl")
    hydra = pytest.importorskip("hydra")
    multi_agent_dir = REPO_ROOT / "examples/python/multi-agent"
    monkeypatch.syspath_prepend(str(multi_agent_dir))
    import pettingzoo_learning_benchmarl as bm_example
    from benchmarl.hydra_config import (
        load_algorithm_config_from_hydra,
        load_experiment_config_from_hydra,
        load_model_config_from_hydra,
    )

    with hydra.initialize_config_dir(
        version_base=None, config_dir=str(multi_agent_dir)
    ):
        cfg = hydra.compose(
            config_name="benchmarl_config",
            overrides=[
                f"algorithm={algo_name}",
                "task.num_agents=4",
                "task.frame_stack=4",
                "task.config_file=custom.cfg",
            ],
        )

    algo_cfg = load_algorithm_config_from_hydra(cfg.algorithm)
    exp_cfg = load_experiment_config_from_hydra(cfg.experiment)
    model_cfg = load_model_config_from_hydra(cfg.model)
    critic_cfg = load_model_config_from_hydra(cfg.critic_model)

    assert type(algo_cfg).__name__ == expected_cls
    assert exp_cfg.prefer_continuous_actions is False
    assert type(model_cfg).__name__ == "CnnConfig"
    assert type(critic_cfg).__name__ == "CnnConfig"
    assert list(model_cfg.cnn_num_cells) == [32, 64, 64]
    assert cfg.task.num_agents == 4
    assert cfg.task.frame_stack == 4
    assert cfg.task.config_file == "custom.cfg"
    assert cfg.task.resolution == "160X120"
    assert bm_example.VizdoomTask.PETTINGZOO.associated_class() is (
        bm_example.VizdoomTaskClass
    )


def test_benchmarl_hydra_example_adapter_gae_seeds_and_cleanup(monkeypatch):
    torch = pytest.importorskip("torch")
    pytest.importorskip("benchmarl")
    pytest.importorskip("pettingzoo")
    torchrl_envs = pytest.importorskip("torchrl.envs")
    torchrl_value = pytest.importorskip("torchrl.objectives.value.functional")
    monkeypatch.syspath_prepend(str(REPO_ROOT / "examples/python/multi-agent"))
    import gymnasium
    import numpy as np
    import pettingzoo_learning_benchmarl as bm_example
    from pettingzoo import ParallelEnv
    from torchrl.envs.libs.pettingzoo import MarlGroupMapType, PettingZooWrapper

    class _FakeMultiAgentEnv(ParallelEnv):
        def __init__(self, *, steps, seed=None, fail_on_reset=False):
            self.possible_agents = ["agent_0", "agent_1"]
            self.agents = list(self.possible_agents)
            self.metadata = {}
            self.init_seed = seed
            self.reset_seeds: list[int | None] = []
            self.closed = False
            self._fail_on_reset = fail_on_reset
            self._steps = list(steps)
            self._cursor = 0
            self._obs_space = gymnasium.spaces.Box(
                0, 255, shape=(4, 4, 3), dtype=np.uint8
            )
            self._act_space = gymnasium.spaces.Discrete(4)

        def observation_space(self, agent):
            return self._obs_space

        def action_space(self, agent):
            return self._act_space

        def reset(self, seed=None, options=None):
            self.reset_seeds.append(seed)
            if self._fail_on_reset:
                raise KeyError("FRAGCOUNT")
            self.agents = list(self.possible_agents)
            obs = {
                a: np.full((4, 4, 3), 255, dtype=np.uint8) for a in self.possible_agents
            }
            infos = {
                "agent_0": {
                    "FRAGCOUNT": 0.0,
                    "recovery": False,
                    "notifications": ["hello"],
                },
                "agent_1": {
                    "FRAGCOUNT": 0.0,
                    "recovery": False,
                    "reset_info": {"FRAGCOUNT": 0.0},
                },
            }
            return obs, infos

        def step(self, actions):
            trunc, recovery = self._steps[self._cursor]
            self._cursor = min(self._cursor + 1, len(self._steps) - 1)
            obs = {
                a: (
                    np.zeros((4, 4, 3), dtype=np.uint8)
                    if trunc
                    else np.full((4, 4, 3), 128, dtype=np.uint8)
                )
                for a in self.possible_agents
            }
            rewards = dict.fromkeys(self.possible_agents, 0.0)
            terms = dict.fromkeys(self.possible_agents, False)
            truncs = dict.fromkeys(self.possible_agents, trunc)
            infos = {
                a: {
                    "FRAGCOUNT": 0.0,
                    "recovery": recovery,
                    "reset_info": {"FRAGCOUNT": 0.0},
                    "notifications": [],
                }
                for a in self.possible_agents
            }
            if trunc:
                self.agents = []
            return obs, rewards, terms, truncs, infos

        def close(self):
            self.closed = True

    # 1. Verify adapter + normalize transform + TorchRL GAE on live, timeout, and recovery
    raw = _FakeMultiAgentEnv(steps=[(False, False), (True, False), (True, True)])
    wrapped_pz = bm_example._BenchmarlAdapterWrapper(raw)
    torchrl_env = PettingZooWrapper(
        env=wrapped_pz,
        group_map=MarlGroupMapType.ALL_IN_ONE_GROUP,
        categorical_actions=True,
        device="cpu",
        return_state=False,
    )
    transforms = bm_example.VizdoomTaskClass(
        "pettingzoo", bm_example.VizdoomTaskConfig().__dict__
    ).get_env_transforms(torchrl_env)
    env = torchrl_envs.TransformedEnv(torchrl_env, torchrl_envs.Compose(*transforms))

    obs_spec = env.observation_spec["agents", "observation"]
    assert obs_spec.dtype == torch.float32
    td_reset = env.reset()
    assert td_reset["agents", "observation"].dtype == torch.float32
    assert torch.allclose(
        td_reset["agents", "observation"],
        torch.ones_like(td_reset["agents", "observation"]),
    )
    assert "reset_info" not in td_reset["agents", "info"].keys()
    assert "notifications" not in td_reset["agents", "info"].keys()

    expected_targets = [0.99, 0.0, 0.0]  # live cut, timeout truncation, recovery
    for idx, expected_target in enumerate(expected_targets):
        td_in = td_reset if idx == 0 else env.reset()
        td_step = env.rand_step(td_in)
        next_obs = td_step["next", "agents", "observation"]
        assert next_obs.dtype == torch.float32
        assert next_obs.min() >= 0.0 and next_obs.max() <= 1.0
        done = td_step["next", "agents", "done"].unsqueeze(0)
        terminated = td_step["next", "agents", "terminated"].unsqueeze(0)
        reward = td_step["next", "agents", "reward"].unsqueeze(0)
        sv = torch.zeros_like(reward)
        next_sv = torch.ones_like(reward)
        _, value_target = torchrl_value.generalized_advantage_estimate(
            gamma=0.99,
            lmbda=0.95,
            state_value=sv,
            next_state_value=next_sv,
            reward=reward,
            done=done,
            terminated=terminated,
            time_dim=0,
        )
        assert torch.allclose(
            value_target, torch.full_like(value_target, expected_target)
        )
    env.close()

    # 2. Verify distinct, repeatable per-worker seeds in SerialEnv without outer seed overrides
    def _collect_serial_seeds(
        base_seed: int,
    ) -> tuple[list[int | None], list[list[int | None]]]:
        created: list[_FakeMultiAgentEnv] = []

        def _fake_make(*, config_file, wrappers=(), seed=None, **kwargs):
            fake = _FakeMultiAgentEnv(steps=[(False, False)], seed=seed)
            created.append(fake)
            env_obj = fake
            for wrapper in wrappers:
                env_obj = wrapper(env_obj)
            return env_obj

        monkeypatch.setattr(bm_example.pettingzoo_wrapper, "make", _fake_make)
        task = bm_example.VizdoomTask.PETTINGZOO.get_task(
            bm_example.VizdoomTaskConfig().__dict__
        )
        eval_env = task.get_env_fun(1, False, seed=base_seed, device="cpu")()
        serial_env = torchrl_envs.SerialEnv(
            2, task.get_env_fun(2, False, seed=base_seed, device="cpu")
        )
        try:
            eval_env.reset()
            serial_env.reset()
            return [c.init_seed for c in created], [c.reset_seeds for c in created]
        finally:
            eval_env.close()
            serial_env.close()

    seeds_a, resets_a = _collect_serial_seeds(7)
    seeds_b, resets_b = _collect_serial_seeds(7)
    assert seeds_a == seeds_b
    assert len(seeds_a) == len(set(seeds_a)) >= 3
    assert seeds_a[0] == 7
    assert all(all(s is None for s in rs) for rs in resets_a)

    # 3. Verify parallel_collection=true is rejected explicitly
    hydra = pytest.importorskip("hydra")
    with hydra.initialize_config_dir(
        version_base=None, config_dir=str(REPO_ROOT / "examples/python/multi-agent")
    ):
        parallel_cfg = hydra.compose(
            config_name="benchmarl_config",
            overrides=["experiment.parallel_collection=true"],
        )
    with pytest.raises(ValueError, match="serial collection"):
        bm_example.build_experiment(parallel_cfg)

    # 4. Verify raw_env is closed when PettingZooWrapper initial reset raises
    failing_created: list[_FakeMultiAgentEnv] = []

    def _fake_failing_make(*, config_file, wrappers=(), seed=None, **kwargs):
        fake = _FakeMultiAgentEnv(steps=[(False, False)], seed=seed, fail_on_reset=True)
        failing_created.append(fake)
        return fake

    monkeypatch.setattr(bm_example.pettingzoo_wrapper, "make", _fake_failing_make)
    task = bm_example.VizdoomTask.PETTINGZOO.get_task(
        bm_example.VizdoomTaskConfig().__dict__
    )
    with pytest.raises(KeyError, match="FRAGCOUNT"):
        task.get_env_fun(1, False, seed=0, device="cpu")()
    assert len(failing_created) == 1 and failing_created[0].closed is True


def test_pettingzoo_wrapper_subpackage_layer_boundaries():
    expected = {
        "__init__.py",
        "core/__init__.py",
        "core/base_env.py",
        "core/parallel_env.py",
        "core/utils.py",
    }
    assert {
        path.relative_to(PETTINGZOO_DIR).as_posix()
        for path in _iter_python_files(PETTINGZOO_DIR)
    } == expected
    for path in _iter_python_files(PAPER_REPRO_DIR):
        for node in ast.walk(ast.parse(path.read_text(encoding="utf-8"))):
            if (
                isinstance(node, ast.ImportFrom)
                and node.module == "vizdoom.pettingzoo_wrapper"
            ):
                assert all(
                    alias.name in {"make", "VizdoomParallelEnv"} for alias in node.names
                )


@pytest.fixture
def paper_envs(monkeypatch):
    pytest.importorskip("pettingzoo")
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from experiments.marl import envs

    return envs


def test_invalid_paper_recipe(paper_envs):
    with pytest.raises(ValueError, match="Either 'scenario' or 'config_file'"):
        paper_envs.make()
    with pytest.raises(ValueError, match="Unknown scenario"):
        paper_envs.make(scenario="nonexistent_scenario")


class _ScriptedDuelEnv:
    """Two-agent env that replays scripted info dicts (engine counters)."""

    def __init__(self, reset_infos, step_infos):
        self.possible_agents = ["agent_0", "agent_1"]
        self.agents = list(self.possible_agents)
        self.metadata = {}
        self._reset_infos = reset_infos
        self._steps = iter(step_infos)

    def reset(self, seed=None, options=None):
        return {a: None for a in self.agents}, self._reset_infos

    def step(self, actions):
        infos = next(self._steps)
        done = {a: False for a in self.agents}
        return (
            {a: None for a in self.agents},
            {a: 0.0 for a in self.agents},
            done,
            done,
            infos,
        )


def _duel_info(frags=0, deaths=0, damage=0, taken=0, ammo=50):
    return {
        "FRAGCOUNT": float(frags),
        "DEATHCOUNT": float(deaths),
        "DAMAGECOUNT": float(damage),
        "DAMAGE_TAKEN": float(taken),
        "SELECTED_WEAPON_AMMO": float(ammo),
    }


def test_recovery_discards_stale_deltas_before_info_filter(paper_envs):
    from experiments.marl.envs.wrappers.rewards import DeathmatchRewardWrapper

    agents = ("agent_0", "agent_1")
    before = {agent: _duel_info(frags=3, ammo=10) for agent in agents}
    after = {
        agent: {**_duel_info(), "recovery": True, "reset_info": _duel_info()}
        for agent in agents
    }
    env = paper_envs.InternalInfoFilter(
        DeathmatchRewardWrapper(_ScriptedDuelEnv(before, [after]))
    )
    env.reset()
    _, rewards, _, _, infos = env.step({})
    assert rewards == dict.fromkeys(agents, 0.0)
    for info in infos.values():
        assert info["recovery"] and "reset_info" not in info


def test_deathmatch_reward_is_zero_sum_for_a_frag_and_charges_ammo(paper_envs):
    from experiments.marl.envs.wrappers.rewards import DeathmatchRewardWrapper

    idle = _duel_info()
    env = _ScriptedDuelEnv(
        {"agent_0": idle, "agent_1": idle},
        [
            # agent_0 fires one rocket (ammo 50 -> 49) and hits for 40 hp
            {
                "agent_0": _duel_info(damage=40, ammo=49),
                "agent_1": _duel_info(taken=40),
            },
            # second rocket kills: +1 frag / +1 death
            {
                "agent_0": _duel_info(frags=1, damage=140, ammo=48),
                "agent_1": _duel_info(deaths=1, taken=140),
            },
            # agent_1 respawns with refilled ammo: refills are free, and
            # nothing else changed -> no reward for either agent
            {
                "agent_0": _duel_info(frags=1, damage=140, ammo=48),
                "agent_1": _duel_info(deaths=1, taken=140, ammo=50),
            },
        ],
    )
    wrapped = DeathmatchRewardWrapper(env)
    wrapped.reset()

    _, r1, *_ = wrapped.step({})
    assert r1["agent_0"] == pytest.approx(40 * 0.0025 - 0.005)
    assert r1["agent_1"] == pytest.approx(-40 * 0.0025)

    _, r2, *_ = wrapped.step({})
    assert r2["agent_0"] == pytest.approx(1.0 + 100 * 0.0025 - 0.005)
    assert r2["agent_1"] == pytest.approx(-1.0 - 100 * 0.0025)
    # a full kill is worth at most 1.25 frag-equivalents, not 2 (old 0.01/hp)
    assert r2["agent_0"] < 1.3

    _, r3, *_ = wrapped.step({})
    assert r3 == {"agent_0": 0.0, "agent_1": 0.0}


def test_deathmatch_reward_penalizes_suicides_and_ignores_counter_resets(paper_envs):
    from experiments.marl.envs.wrappers.rewards import DeathmatchRewardWrapper

    idle = _duel_info()
    env = _ScriptedDuelEnv(
        {"agent_0": idle, "agent_1": idle},
        [
            # agent_0 blows itself up: ZDoom decrements FRAGCOUNT, DEATHCOUNT +1
            {"agent_0": _duel_info(frags=-1, deaths=1, taken=100), "agent_1": idle},
            # per-episode engine counters drop back to zero on a hidden reset:
            # monotonic counters must not produce a (negative) reward
            {"agent_0": _duel_info(frags=-1), "agent_1": idle},
        ],
    )
    wrapped = DeathmatchRewardWrapper(env)
    wrapped.reset()

    _, r1, *_ = wrapped.step({})
    assert r1["agent_0"] == pytest.approx(-1.0 - 1.0 - 100 * 0.0025)
    assert r1["agent_1"] == 0.0

    _, r2, *_ = wrapped.step({})
    assert r2 == {"agent_0": 0.0, "agent_1": 0.0}


def test_deathmatch_reward_does_not_bill_the_respawn_frame_as_ammo_spent(paper_envs):
    from experiments.marl.envs.wrappers.rewards import DeathmatchRewardWrapper

    idle = _duel_info(ammo=47)
    env = _ScriptedDuelEnv(
        {"agent_0": idle, "agent_1": idle},
        [
            # agent_0 dies (already rewarded by DEATHCOUNT), ammo still 47
            {"agent_0": _duel_info(deaths=1, taken=100, ammo=47), "agent_1": idle},
            # respawn frame: no weapon selected yet -> SELECTED_WEAPON_AMMO = -1
            {"agent_0": _duel_info(deaths=1, taken=100, ammo=-1), "agent_1": idle},
            # weapon back, ammo carried over
            {"agent_0": _duel_info(deaths=1, taken=100, ammo=47), "agent_1": idle},
            # a real shot afterwards is still charged
            {"agent_0": _duel_info(deaths=1, taken=100, ammo=46), "agent_1": idle},
        ],
    )
    wrapped = DeathmatchRewardWrapper(env)
    wrapped.reset()
    _, r1, *_ = wrapped.step({})
    assert r1["agent_0"] == pytest.approx(-1.0 - 100 * 0.0025)
    _, r2, *_ = wrapped.step({})
    assert r2["agent_0"] == 0.0
    _, r3, *_ = wrapped.step({})
    assert r3["agent_0"] == 0.0
    _, r4, *_ = wrapped.step({})
    assert r4["agent_0"] == pytest.approx(-0.005)


def test_deathmatch_reward_works_without_ammo_variable(paper_envs):
    from experiments.marl.envs.wrappers.rewards import DeathmatchRewardWrapper

    idle = {k: v for k, v in _duel_info().items() if k != "SELECTED_WEAPON_AMMO"}
    hit = dict(idle, DAMAGECOUNT=10.0)
    env = _ScriptedDuelEnv(
        {"agent_0": idle, "agent_1": idle}, [{"agent_0": hit, "agent_1": idle}]
    )
    wrapped = DeathmatchRewardWrapper(env)
    wrapped.reset()
    _, rewards, *_ = wrapped.step({})
    assert rewards["agent_0"] == pytest.approx(10 * 0.0025)


class _ScriptedRoundEnv:
    """Two-agent env replaying reset infos (one per reset) and step infos."""

    def __init__(self, reset_infos, step_infos, truncate_at=None):
        self.possible_agents = ["agent_0", "agent_1"]
        self.agents = list(self.possible_agents)
        self.metadata = {}
        self._resets = iter(reset_infos)
        self._steps = iter(step_infos)
        self._truncate_at = truncate_at
        self.reset_calls = 0
        self.step_calls = 0

    def reset(self, seed=None, options=None):
        self.reset_calls += 1
        return {a: None for a in self.agents}, next(self._resets)

    def step(self, actions):
        self.step_calls += 1
        infos = next(self._steps)
        truncated = (
            self._truncate_at is not None and self.step_calls >= self._truncate_at
        )
        return (
            {a: None for a in self.agents},
            {a: 0.0 for a in self.agents},
            {a: False for a in self.agents},
            {a: truncated for a in self.agents},
            infos,
        )


def _hs_info(
    deaths=0, damage=0, taken=0, ammo=1, dead=0, yaw_mdeg=10000, fired=0, over=0
):
    return {
        "DEATHCOUNT": float(deaths),
        "DAMAGECOUNT": float(damage),
        "DAMAGE_TAKEN": float(taken),
        "SELECTED_WEAPON_AMMO": float(ammo),
        "DEAD": float(dead),
        "USER53": float(over),
        "USER54": 0.0 if dead else 1.0,
        "USER55": 1.0,
        "USER56": float(fired),
        "USER59": float(yaw_mdeg),
    }


def _hs_pair(shooter, hider):
    return {"agent_0": shooter, "agent_1": hider}


def test_hide_and_seek_round_outcome_is_zero_sum_with_damage_and_yaw_shaping(
    paper_envs,
):
    from experiments.marl.envs.wrappers.rewards import HideAndSeekRewardWrapper

    gamma, yaw_scale, dmg = 0.99, 0.05, 0.0025
    env = _ScriptedRoundEnv(
        [_hs_pair(_hs_info(yaw_mdeg=18000), _hs_info(ammo=0))],
        [
            # shooter turns towards the hider (18 -> 9 deg) and fires (USER56)
            _hs_pair(_hs_info(yaw_mdeg=9000, ammo=0, fired=1), _hs_info(ammo=0)),
            # splash for 40 hp
            _hs_pair(
                _hs_info(yaw_mdeg=9000, damage=40, ammo=0, fired=1),
                _hs_info(ammo=0, taken=40),
            ),
            # kill: hider death ends the round
            _hs_pair(
                _hs_info(yaw_mdeg=9000, damage=140, ammo=0, fired=2),
                _hs_info(ammo=0, taken=140, deaths=1),
            ),
        ],
    )
    wrapped = HideAndSeekRewardWrapper(env, gamma=gamma, yaw_shaping=yaw_scale)
    _, infos = wrapped.reset()
    assert infos["agent_0"]["hide_and_seek_role_code"] == 0.0
    assert infos["agent_1"]["hide_and_seek_role_code"] == 1.0
    assert infos["agent_0"]["hide_and_seek_spawn_retries"] == 0.0

    _, r1, term, trunc, infos = wrapped.step({})
    phi_prev, phi_now = -18000 / 1000 / 180, -9000 / 1000 / 180
    assert r1["agent_0"] == pytest.approx(yaw_scale * (gamma * phi_now - phi_prev))
    assert r1["agent_1"] == 0.0
    assert infos["agent_0"]["hide_and_seek_rocket_shots"] == 1.0
    assert not any(term.values())

    _, r2, *_ = wrapped.step({})
    assert r2["agent_0"] == pytest.approx(
        40 * dmg + yaw_scale * (gamma * phi_now - phi_now)
    )
    assert r2["agent_1"] == pytest.approx(-40 * dmg)

    _, r3, term, trunc, infos = wrapped.step({})
    # terminal: phi(s') = 0, so the potential term is -phi(s)
    assert r3["agent_0"] == pytest.approx(1.0 + 100 * dmg + yaw_scale * (0.0 - phi_now))
    assert r3["agent_1"] == pytest.approx(-1.0 - 100 * dmg)
    assert all(term.values()) and not any(trunc.values())
    assert infos["agent_0"]["hide_and_seek_outcome_code"] == 1.0  # shooter_win
    assert infos["agent_0"]["hide_and_seek_rocket_shots"] == 2.0
    assert wrapped.agents == []


def test_hide_and_seek_budget_flag_ends_round_as_hider_escape(paper_envs):
    from experiments.marl.envs.wrappers.rewards import HideAndSeekRewardWrapper

    idle = _hs_info(yaw_mdeg=0)
    env = _ScriptedRoundEnv(
        [_hs_pair(idle, _hs_info(ammo=0))],
        [
            _hs_pair(_hs_info(yaw_mdeg=0, fired=20, ammo=0), _hs_info(ammo=0)),
            _hs_pair(_hs_info(yaw_mdeg=0, fired=20, ammo=0, over=1), _hs_info(ammo=0)),
        ],
    )
    wrapped = HideAndSeekRewardWrapper(env, yaw_shaping=0.0)
    wrapped.reset()
    _, r1, term, *_ = wrapped.step({})
    assert r1 == {"agent_0": 0.0, "agent_1": 0.0}
    assert not any(term.values())
    _, r2, term, trunc, infos = wrapped.step({})
    assert r2 == {"agent_0": -1.0, "agent_1": 1.0}
    assert all(term.values()) and not any(trunc.values())
    assert infos["agent_1"]["hide_and_seek_outcome_code"] == 3.0  # hider_escape


def test_hide_and_seek_timeout_is_hider_escape_and_shooter_death_is_hider_win(
    paper_envs,
):
    from experiments.marl.envs.wrappers.rewards import HideAndSeekRewardWrapper

    idle = _hs_info(yaw_mdeg=0)
    env = _ScriptedRoundEnv(
        [_hs_pair(idle, idle), _hs_pair(idle, idle)],
        [
            _hs_pair(idle, idle),
            _hs_pair(_hs_info(yaw_mdeg=0, deaths=1, dead=1), idle),
        ],
        truncate_at=1,
    )
    wrapped = HideAndSeekRewardWrapper(env, yaw_shaping=0.0)
    wrapped.reset()
    _, rewards, term, trunc, infos = wrapped.step({})
    assert rewards == {"agent_0": -1.0, "agent_1": 1.0}
    assert all(trunc.values()) and not any(term.values())
    assert infos["agent_0"]["hide_and_seek_outcome_code"] == 3.0

    wrapped.reset()
    _, rewards, term, trunc, infos = wrapped.step({})
    assert rewards == {"agent_0": -1.0, "agent_1": 1.0}
    assert all(term.values())
    assert infos["agent_0"]["hide_and_seek_outcome_code"] == 2.0  # hider_win


def test_hide_and_seek_rerolls_a_reset_with_a_telefragged_player(paper_envs):
    from experiments.marl.envs.wrappers.rewards import HideAndSeekRewardWrapper

    stomped = _hs_pair(_hs_info(deaths=1, dead=1, taken=100), _hs_info(damage=100))
    clean = _hs_pair(_hs_info(), _hs_info(ammo=0))
    env = _ScriptedRoundEnv([stomped, clean], [_hs_pair(_hs_info(), _hs_info(ammo=0))])
    wrapped = HideAndSeekRewardWrapper(env, yaw_shaping=0.0)
    _, infos = wrapped.reset()
    assert env.reset_calls == 2
    assert infos["agent_0"]["DEATHCOUNT"] == 0.0
    assert infos["agent_0"]["hide_and_seek_spawn_retries"] == 1.0
    # the stomp is not counted as a death of the new round
    _, rewards, term, *_ = wrapped.step({})
    assert rewards == {"agent_0": 0.0, "agent_1": 0.0}
    assert not any(term.values())


def test_hide_and_seek_pit_death_is_hider_suicide_and_pit_damage_is_not_shaped(
    paper_envs,
):
    from experiments.marl.envs.wrappers.rewards import HideAndSeekRewardWrapper

    idle = _hs_info(yaw_mdeg=0)
    env = _ScriptedRoundEnv(
        [_hs_pair(idle, _hs_info(ammo=0))],
        # the hider takes 100 damage from the pit and dies; the shooter dealt nothing
        [_hs_pair(idle, _hs_info(ammo=0, taken=100, deaths=1, dead=1))],
    )
    wrapped = HideAndSeekRewardWrapper(env, yaw_shaping=0.0)
    wrapped.reset()
    _, rewards, term, _, infos = wrapped.step({})
    assert rewards == {"agent_0": 1.0, "agent_1": -1.0}
    assert all(term.values())
    assert infos["agent_0"]["hide_and_seek_outcome_code"] == 5.0  # hider_suicide


def test_hide_and_seek_falls_back_to_ammo_drop_without_acs_counter(paper_envs):
    from experiments.marl.envs.wrappers.rewards import HideAndSeekRewardWrapper

    def bare(ammo, deaths=0):
        return {"DEATHCOUNT": float(deaths), "SELECTED_WEAPON_AMMO": float(ammo)}

    env = _ScriptedRoundEnv(
        [_hs_pair(bare(1), bare(0))],
        [
            _hs_pair(bare(0), bare(0)),
            _hs_pair(bare(1), bare(0)),
            _hs_pair(bare(0), bare(0)),
        ],
    )
    wrapped = HideAndSeekRewardWrapper(env)
    wrapped.reset()
    shots = [
        wrapped.step({})[4]["agent_0"]["hide_and_seek_rocket_shots"] for _ in range(3)
    ]
    assert shots == [1.0, 1.0, 2.0]


class _ScriptedInfoEnv:
    """Two-agent env with fixed observations and scripted rewards/infos."""

    metadata = {}

    def __init__(self, observation, reset_infos, steps):
        self.possible_agents = ["agent_0", "agent_1"]
        self.agents = list(self.possible_agents)
        self._observation = observation
        self._reset_infos = reset_infos
        self._steps = iter(steps)

    def observation_space(self, agent):
        if isinstance(self._observation, dict):
            return spaces.Dict(
                {
                    key: spaces.Box(0, 255, shape=value.shape, dtype=np.uint8)
                    for key, value in self._observation.items()
                }
            )
        return spaces.Box(0, 255, shape=self._observation.shape, dtype=np.uint8)

    def action_space(self, agent):
        return spaces.Discrete(2)

    def reset(self, seed=None, options=None):
        infos = {agent: dict(info) for agent, info in self._reset_infos.items()}
        return {agent: self._observation for agent in self.agents}, infos

    def step(self, actions):
        rewards, infos = next(self._steps)
        done = {agent: False for agent in self.agents}
        return (
            {agent: self._observation for agent in self.agents},
            dict(rewards),
            done,
            done,
            {agent: dict(info) for agent, info in infos.items()},
        )


def test_vector_obs_adds_vector_next_to_the_image_observation(paper_envs):
    from experiments.marl.envs.modalities.vector import (
        SCENARIO_VECTOR_OBS,
        VectorStateObservationWrapper,
    )

    spec = SCENARIO_VECTOR_OBS["health_gathering_multi_agent"]
    image = np.zeros((4, 4, 3), dtype=np.uint8)
    env = VectorStateObservationWrapper(
        _ScriptedInfoEnv(
            image,
            {"agent_0": {"HEALTH": 100.0}, "agent_1": {"HEALTH": 50.0}},
            [({}, {"agent_0": {"HEALTH": 80.0}, "agent_1": {"HEALTH": 20.0}})],
        ),
        spec,
    )

    space = env.observation_space("agent_0")
    assert set(space.spaces) == {"observation", "vector"}
    assert space["vector"].shape == (2,)

    obs, _ = env.reset()
    assert obs["agent_0"]["observation"] is image
    # Own health first, then the other agents' in possible_agents order.
    np.testing.assert_allclose(obs["agent_0"]["vector"], [1.0, 0.5])
    np.testing.assert_allclose(obs["agent_1"]["vector"], [0.5, 1.0])

    obs, *_ = env.step({"agent_0": 0, "agent_1": 0})
    np.testing.assert_allclose(obs["agent_0"]["vector"], [0.8, 0.2])


def test_vector_obs_keeps_existing_dict_observation_keys(paper_envs):
    from experiments.marl.envs.modalities.vector import (
        SCENARIO_VECTOR_OBS,
        VectorStateObservationWrapper,
    )

    spec = SCENARIO_VECTOR_OBS["health_gathering_multi_agent"]
    observation = {
        "observation": np.zeros((4, 4, 3), dtype=np.uint8),
        "audio": np.zeros((4, 4, 2), dtype=np.uint8),
    }
    env = VectorStateObservationWrapper(
        _ScriptedInfoEnv(
            observation,
            {"agent_0": {"HEALTH": 100.0}, "agent_1": {"HEALTH": 100.0}},
            [],
        ),
        spec,
    )

    assert set(env.observation_space("agent_0").spaces) == {
        "observation",
        "audio",
        "vector",
    }
    obs, _ = env.reset()
    assert set(obs["agent_0"]) == {"observation", "audio", "vector"}


@pytest.mark.parametrize("agg, expected", [("sum", 3.0), ("mean", 1.5)])
def test_shared_reward_pools_rewards_and_keeps_individual_reward(
    paper_envs, agg, expected
):
    from experiments.marl.envs.wrappers.rewards import SharedRewardWrapper

    env = SharedRewardWrapper(
        _ScriptedInfoEnv(
            np.zeros((4, 4, 3), dtype=np.uint8),
            {"agent_0": {}, "agent_1": {}},
            [({"agent_0": 2.0, "agent_1": 1.0}, {"agent_0": {}, "agent_1": {}})],
        ),
        agg=agg,
    )

    _, infos = env.reset()
    assert infos["agent_0"]["individual_reward"] == 0.0
    _, rewards, _, _, infos = env.step({"agent_0": 0, "agent_1": 0})
    assert rewards == {"agent_0": expected, "agent_1": expected}
    assert infos["agent_0"]["individual_reward"] == 2.0
    assert infos["agent_1"]["individual_reward"] == 1.0


@pytest.mark.skipif(os.name != "posix", reason="POSIX multiplayer backend")
def test_health_gathering_vector_obs_with_continuous_actions(paper_envs):
    env = paper_envs.make(
        scenario="health_gathering_multi_agent",
        num_agents=2,
        resolution="160X120",
        timeout=300,
        barrier_timeout=10.0,
        skip_frames=4,
        async_mode=False,
        ticrate=35,
        seed=7,
        port=48390,
        verbose=False,
        vector_obs=True,
        continuous_actions=True,
    )
    try:
        action_space = env.action_space("agent_0")
        assert isinstance(action_space, spaces.Box)
        obs, infos = env.reset(seed=7)
        for agent in env.possible_agents:
            assert set(obs[agent]) == {"observation", "vector"}
            assert obs[agent]["vector"].shape == (2,)
            assert obs[agent]["vector"][0] == pytest.approx(
                infos[agent]["HEALTH"] / 100.0
            )
        actions = {
            agent: np.ones(action_space.shape, dtype=np.float32) for agent in env.agents
        }
        obs, rewards, _, _, infos = env.step(actions)
        assert set(rewards) == set(env.possible_agents)
        assert all("death_penalty" in infos[agent] for agent in env.possible_agents)
    finally:
        env.close()


def test_vector_obs_caches_observation_space_identity(paper_envs):
    from experiments.marl.envs.modalities.vector import (
        VectorObsSpec,
        VectorStateObservationWrapper,
    )

    class _ImageEnv:
        possible_agents = ["agent_0", "agent_1"]
        agents = ["agent_0", "agent_1"]

        def observation_space(self, agent):
            return spaces.Box(0, 255, shape=(4, 4, 3), dtype=np.uint8)

        def action_space(self, agent):
            return spaces.Discrete(2)

    wrapped = VectorStateObservationWrapper(
        _ImageEnv(), VectorObsSpec(keys=("HEALTH",), scale={"HEALTH": 100.0})
    )
    assert wrapped.observation_space("agent_0") is wrapped.observation_space("agent_0")
    assert wrapped.observation_space("agent_1") is wrapped.observation_space("agent_1")


def test_passive_wrappers_retire_agents_and_preserve_terminal_rewards(paper_envs):
    from experiments.marl.envs.modalities.vector import (
        VectorObsSpec,
        VectorStateObservationWrapper,
    )
    from experiments.marl.envs.wrappers.rewards import (
        DeathmatchRewardWrapper,
        SharedRewardWrapper,
    )

    step_infos = {
        "agent_0": {
            "FRAGCOUNT": 1.0,
            "DEATHCOUNT": 0.0,
            "DAMAGECOUNT": 100.0,
            "DAMAGE_TAKEN": 0.0,
            "SELECTED_WEAPON_AMMO": 9.0,
            "HEALTH": 100.0,
        },
        "agent_1": {
            "FRAGCOUNT": 0.0,
            "DEATHCOUNT": 1.0,
            "DAMAGECOUNT": 0.0,
            "DAMAGE_TAKEN": 100.0,
            "SELECTED_WEAPON_AMMO": 10.0,
            "HEALTH": 0.0,
        },
    }
    reset_infos = {
        a: {
            "FRAGCOUNT": 0.0,
            "DEATHCOUNT": 0.0,
            "DAMAGECOUNT": 0.0,
            "DAMAGE_TAKEN": 0.0,
            "SELECTED_WEAPON_AMMO": 10.0,
            "HEALTH": 100.0,
        }
        for a in ("agent_0", "agent_1")
    }

    class _EndingEnv:
        possible_agents = ["agent_0", "agent_1"]

        def __init__(self):
            self.agents = list(self.possible_agents)

        def observation_space(self, agent):
            return spaces.Box(0, 255, shape=(4, 4, 3), dtype=np.uint8)

        def action_space(self, agent):
            return spaces.Discrete(2)

        def reset(self, seed=None, options=None):
            self.agents = list(self.possible_agents)
            obs = {a: np.zeros((4, 4, 3), dtype=np.uint8) for a in self.agents}
            return obs, {a: dict(info) for a, info in reset_infos.items()}

        def step(self, actions):
            if not self.agents:
                return {}, {}, {}, {}, {}
            acted = list(self.agents)
            self.agents = []
            obs = {a: np.zeros((4, 4, 3), dtype=np.uint8) for a in acted}
            return (
                obs,
                dict.fromkeys(acted, 0.0),
                dict.fromkeys(acted, True),
                dict.fromkeys(acted, False),
                {a: dict(step_infos[a]) for a in acted},
            )

    base = _EndingEnv()
    env = VectorStateObservationWrapper(
        SharedRewardWrapper(DeathmatchRewardWrapper(base), agg="mean"),
        VectorObsSpec(keys=("HEALTH",), scale={"HEALTH": 100.0}),
    )

    for _ in range(2):
        obs, _ = env.reset()
        assert env.agents == ["agent_0", "agent_1"]
        assert set(obs) == {"agent_0", "agent_1"}
        obs, rewards, term, trunc, infos = env.step({"agent_0": 0, "agent_1": 0})
        assert env.agents == []
        assert set(rewards) == {"agent_0", "agent_1"}
        assert infos["agent_0"]["individual_reward"] > 0.0
        assert infos["agent_1"]["individual_reward"] < 0.0
        assert env.step({"agent_0": 0, "agent_1": 0}) == ({}, {}, {}, {}, {})


@pytest.mark.parametrize("evaluation", [False, True])
def test_communication_wrapper_sanitizes_hidden_vars_in_info_and_reset_info(
    paper_envs, evaluation
):
    from experiments.marl.communication_eval_wrapper import CommunicationEvalWrapper
    from experiments.marl.envs.modalities.communication import CommunicationWrapper
    from experiments.marl.envs.modalities.vector import (
        VectorObsSpec,
        VectorStateObservationWrapper,
    )

    class _ChatBaseEnv:
        possible_agents = ["agent_0", "agent_1"]
        agents = ["agent_0", "agent_1"]
        available_buttons = (
            Button.MOVE_FORWARD,
            Button.MOVE_BACKWARD,
            Button.MOVE_LEFT,
            Button.MOVE_RIGHT,
            Button.TURN_LEFT,
            Button.TURN_RIGHT,
            Button.USE,
        )

        def action_space(self, agent):
            return spaces.Discrete(1 << len(self.available_buttons))

        def observation_space(self, agent):
            return spaces.Box(0, 255, shape=(4, 4, 3), dtype=np.uint8)

        def send_game_command(self, command, agent_id=0):
            pass

        def reset(self, seed=None, options=None):
            self.agents = self.possible_agents[:]
            obs = {a: np.zeros((4, 4, 3), dtype=np.uint8) for a in self.agents}
            infos = {
                a: {
                    "step": 0,
                    "USER43": 2.0,
                    "USER44": 0.0,
                    "USER48": 1.0,
                    "notifications": [""],
                }
                for a in self.agents
            }
            return obs, infos

        def step(self, actions):
            obs = {a: np.zeros((4, 4, 3), dtype=np.uint8) for a in self.agents}
            infos = {
                a: {
                    "step": 0,
                    "recovery": True,
                    "USER43": 2.0,
                    "USER44": 0.0,
                    "USER48": 1.0,
                    "notifications": ["RED"],
                    "reset_info": {"USER43": 99.0, "USER48": 88.0, "step": 0},
                }
                for a in self.agents
            }
            return (
                obs,
                dict.fromkeys(self.agents, 0.0),
                dict.fromkeys(self.agents, False),
                dict.fromkeys(self.agents, True),
                infos,
            )

        def close(self):
            pass

    chat = (
        CommunicationEvalWrapper(_ChatBaseEnv(), observer_info=True)
        if evaluation
        else CommunicationWrapper(_ChatBaseEnv())
    )
    wrapped = VectorStateObservationWrapper(
        chat, VectorObsSpec(keys=("USER43", "USER48"))
    )
    obs, infos = wrapped.reset()
    assert chat.state_space.contains(chat.state())
    for agent in wrapped.possible_agents:
        assert "USER43" not in infos[agent]
        assert "USER48" not in infos[agent]
        np.testing.assert_array_equal(
            obs[agent]["vector"], np.zeros(4, dtype=np.float32)
        )

    clean = obs["agent_0"]["features"].copy()
    obs, _, _, truncated, infos = wrapped.step(
        {"agent_0": np.array([0, 1]), "agent_1": np.array([0, 0])}
    )
    assert all(truncated.values())
    assert infos["agent_0"]["communication_messages_sent"] == 1
    if evaluation:
        assert infos["agent_0"]["communication_messages_delivered"] == 1
    assert infos["agent_0"]["communication_send_available"] == 1
    assert obs["agent_0"]["notifications"].any()
    np.testing.assert_array_equal(obs["agent_0"]["features"], clean)
    np.testing.assert_array_equal(chat.state()["features"][0], clean)
    for agent in wrapped.possible_agents:
        assert "USER43" not in infos[agent]
        assert "USER48" not in infos[agent]
        assert "USER43" not in infos[agent]["reset_info"]
        assert "USER48" not in infos[agent]["reset_info"]
        np.testing.assert_array_equal(
            obs[agent]["vector"], np.zeros(4, dtype=np.float32)
        )


@pytest.mark.parametrize("stack", [1, 4])
def test_spectrogram_preserves_frame_and_agent_order(paper_envs, monkeypatch, stack):
    from unittest.mock import Mock

    from experiments.marl.envs.modalities import audio

    stereo_spectrogram = audio.stereo_spectrogram
    transform = Mock(wraps=stereo_spectrogram)
    monkeypatch.setattr(audio, "stereo_spectrogram", transform)

    monkeypatch.setattr(
        paper_envs.VizdoomParallelEnv, "_spawn_agent_worker_process", lambda self: None
    )
    env = paper_envs.make(
        scenario="simple_tag_audio",
        num_agents=4,
        resolution="16X12",
        frame_stack=stack,
        apply_scenario_wrapper=False,
    )
    try:
        core = env.unwrapped
        assert core.audio_sampling_rate == 22050 and core.audio_buffer_size == 8
        assert env.state_space.contains(env.state())
        rng = np.random.default_rng(43)
        expected = {}

        def advance(reset):
            frames = {}
            for agent in core.agents:
                pcm = rng.integers(-32768, 32768, (5040, 2), dtype=np.int16)
                frames[agent] = {
                    "observation": np.zeros((12, 16, 3), np.uint8),
                    "audio": pcm,
                }
                plane = stereo_spectrogram(pcm, 12, 16)
                expected[agent] = (
                    [plane] * stack if reset else [*expected[agent][1:], plane]
                )
            return core._stack_observations(frames, reset=reset)

        monkeypatch.setattr(core, "reset", lambda **kwargs: (advance(True), {}))

        def step(actions):
            recovery = bool(actions.get("recover"))
            return (
                advance(recovery),
                {},
                {},
                {},
                {a: {"recovery": recovery} for a in core.agents},
            )

        monkeypatch.setattr(core, "step", step)
        assert transform.call_count == 0
        for event in (
            "reset",
            "step",
            "step",
            "step",
            "step",
            "recovery",
            "step",
            "reset",
        ):
            transform.reset_mock()
            obs = (
                env.reset()[0]
                if event == "reset"
                else env.step({"recover": event == "recovery"})[0]
            )
            for agent, frame in obs.items():
                assert env.observation_space(agent) is env.observation_space(agent)
                assert env.observation_space(agent).contains(frame)
                assert frame["audio"].shape == (12, 16, 2 * stack)
                assert frame["audio"].dtype == np.uint8
                np.testing.assert_array_equal(
                    frame["audio"], np.concatenate(expected[agent], axis=-1)
                )
            state = env.state()
            assert env.state_space.contains(state)
            np.testing.assert_array_equal(
                state["audio"],
                np.concatenate([obs[a]["audio"] for a in env.possible_agents], axis=-1),
            )
            np.testing.assert_array_equal(
                env.state_observation("agent_0")["audio"], obs["agent_0"]["audio"]
            )
            assert transform.call_count == len(core.agents)
    finally:
        env.close()


@pytest.mark.parametrize("prefix", ["pettingzoo_wrapper", "vizdoom.pettingzoo_wrapper"])
@pytest.mark.parametrize(
    "module,name",
    [
        ("modalities.audio", "stereo_spectrogram"),
        ("audio_observations", "stereo_spectrogram"),
        ("modalities.vector", "VectorObsSpec"),
        ("vector_obs", "VectorObsSpec"),
        ("modalities.communication", "CommunicationWrapper"),
        ("communication", "CommunicationWrapper"),
        ("wrappers.rewards", "DeathmatchRewardWrapper"),
        ("reward_wrappers", "DeathmatchRewardWrapper"),
        ("wrappers.common", "SharedRewardWrapper"),
        ("info_wrappers", "SharedRewardWrapper"),
        ("scenarios", "ScenarioSpec"),
    ],
)
def test_legacy_env_pickle_globals(paper_envs, prefix, module, name):
    import io

    from experiments.marl.bot_eval_policy import _CompatUnpickler

    obj = _CompatUnpickler(io.BytesIO(f"c{prefix}.{module}\n{name}\n.".encode())).load()
    assert obj.__name__ == name
    assert obj.__module__.startswith("experiments.marl.envs.")


@pytest.mark.parametrize(
    "args,shaped",
    [
        ([], True),
        (["--config", "custom.cfg"], False),
        (["--config", "custom.cfg", "--frag-shaping"], True),
    ],
)
def test_ppo_rollout_consumes_frag_deltas_and_ignores_recovery(
    monkeypatch, args, shaped
):
    pytest.importorskip("torch")
    pytest.importorskip("pettingzoo")
    monkeypatch.syspath_prepend(str(EXAMPLES_DIR / "multi-agent"))
    from unittest.mock import Mock

    from pettingzoo import ParallelEnv

    import pettingzoo_learning as ppo

    class Duel(_ScriptedInfoEnv, ParallelEnv):
        def step(self, actions):
            obs, rewards, terms, truncs, infos = super().step(actions)
            if infos["agent_0"].get("recovery"):
                self.agents = []
                truncs = dict.fromkeys(infos, True)
            return obs, rewards, terms, truncs, infos

        def reset(self, seed=None, options=None):
            self.agents = self.possible_agents[:]
            return super().reset(seed, options)

        def __init__(self, config_file, **kwargs):
            assert config_file == (
                Path("custom.cfg")
                if args
                else Path(ppo.vzd.scenarios_path) / "multi_duel.cfg"
            )
            raw = {"agent_0": 2.0, "agent_1": 3.0}
            super().__init__(
                np.zeros((64, 64, 3), np.uint8),
                {a: {"FRAGCOUNT": 4} for a in raw},
                [
                    (raw, {"agent_0": {"FRAGCOUNT": 5}, "agent_1": {"FRAGCOUNT": 3}}),
                    (
                        dict.fromkeys(raw, 0.0),
                        {a: {"FRAGCOUNT": 0, "recovery": True} for a in raw},
                    ),
                ],
            )

    spy = Mock(wraps=ppo.compute_gae)
    monkeypatch.setattr(ppo, "compute_gae", spy)
    monkeypatch.setattr(ppo.pettingzoo_wrapper, "VizdoomParallelEnv", Duel)
    monkeypatch.setattr(
        sys, "argv", ["ppo", *args, "--total-steps", "2", "--update-epochs", "0"]
    )
    ppo.main()
    rewards, _, dones = spy.call_args.args[:3]
    np.testing.assert_array_equal(dones.numpy(), [[0, 0], [1, 1]])
    np.testing.assert_array_equal(
        rewards.numpy(), [[1, -1] if shaped else [2, 3], [0, 0]]
    )


@pytest.mark.parametrize("prefix", ["pettingzoo_wrapper", "vizdoom.pettingzoo_wrapper"])
def test_legacy_factory_partial_and_evaluator_globals(paper_envs, monkeypatch, prefix):
    import io
    import pickle
    from functools import partial

    from experiments import duel_validity_eval, eval_utils, hide_and_seek_validity
    from experiments.marl.bot_eval_policy import _CompatUnpickler
    from experiments.marl.envs.wrappers.rewards import DeathmatchRewardWrapper

    def load(data):
        return _CompatUnpickler(io.BytesIO(data)).load()

    payload = pickle.dumps(partial(paper_envs.make, scenario="multi_duel"), protocol=0)
    assert b"cexperiments.marl.envs\nmake\n" in payload
    factory = load(
        payload.replace(
            b"cexperiments.marl.envs\nmake\n", f"c{prefix}\nmake\n".encode()
        )
    )
    assert factory.func is paper_envs.make
    monkeypatch.setattr(
        paper_envs.VizdoomParallelEnv, "_spawn_agent_worker_process", lambda self: None
    )
    env = factory()
    try:
        assert isinstance(env.env, DeathmatchRewardWrapper)
    finally:
        env.close()
    assert (
        load(f"c{prefix}\nVizdoomParallelEnv\n.".encode())
        is paper_envs.VizdoomParallelEnv
    )
    for module, symbol in [
        ("eval_utils", eval_utils.make_env),
        ("duel_validity_eval", duel_validity_eval.Job),
        ("hide_and_seek_validity", hide_and_seek_validity.HSJob),
    ]:
        assert load(f"c{prefix}.{module}\n{symbol.__name__}\n.".encode()) is symbol
    for retired in ("base_pettingzoo_env_pipes", "base_pettingzoo_env_shm"):
        with pytest.raises(ModuleNotFoundError):
            load(f"c{prefix}.{retired}\nVizdoomParallelEnv\n.".encode())


@pytest.mark.parametrize("paper", [False, True])
@pytest.mark.parametrize("mid_chain", [False, True])
@pytest.mark.parametrize("invalid", [None, 42])
def test_invalid_wrapper_closes_last_valid_env(
    paper_envs, monkeypatch, paper, mid_chain, invalid
):
    from pettingzoo import ParallelEnv
    from pettingzoo.utils.wrappers import BaseParallelWrapper

    from vizdoom import pettingzoo_wrapper

    closed = []

    class Base(ParallelEnv):
        audio_observations = False

        def __init__(self, **kwargs):
            pass

        def close(self):
            closed.append("base")

    class Outer(BaseParallelWrapper):
        def close(self):
            closed.append("outer")
            super().close()

    factory = paper_envs if paper else pettingzoo_wrapper
    monkeypatch.setattr(factory, "VizdoomParallelEnv", Base)
    wrappers = [lambda env: invalid]
    if mid_chain:
        wrappers = [Outer, *wrappers, Outer]
    with pytest.raises(TypeError, match="must return a ParallelEnv"):
        factory.make(
            config_file=str(REPO_ROOT / "scenarios/multi_duel.cfg"), wrappers=wrappers
        )
    assert closed == (["outer", "base"] if mid_chain else ["base"])


def test_hide_and_seek_recovery_invalidates_round(paper_envs):
    from unittest.mock import Mock

    from experiments import hide_and_seek_validity as hs
    from experiments.marl.envs.wrappers.rewards import HideAndSeekRewardWrapper

    initial = _hs_pair(_hs_info(yaw_mdeg=80000), _hs_info())
    recovered = _hs_pair(_hs_info(damage=100, fired=5), _hs_info())
    for info in recovered.values():
        info.update(recovery=True, reset_info=info.copy())
    env = HideAndSeekRewardWrapper(
        _ScriptedRoundEnv([initial], [recovered], truncate_at=1), yaw_shaping=1
    )
    env.reset()
    transition = env.step({})
    _, rewards, terms, truncs, infos = transition
    assert not env.agents and not any(terms.values()) and all(truncs.values())
    assert rewards == dict.fromkeys(initial, 0.0)
    for info in infos.values():
        assert hs.OUTCOME_NAMES[info["hide_and_seek_outcome_code"]] == "invalid"
        assert info["hide_and_seek_rocket_shots"] == 0

    replay = Mock()
    replay.debug_status.return_value = {"recovery_count": 0}
    replay.reset.return_value = (
        {a: np.zeros((2, 2, 3), np.uint8) for a in initial},
        {a: dict(POSITION_X=0, POSITION_Y=1) for a in initial},
    )
    replay.step.return_value = transition
    controller = Mock()
    controller.act.return_value = 0
    controller.entropy.return_value = None
    stats = hs.HSEpisodeStats(
        1, "self", "a", "b", "none", "none", "deterministic", 42, 0
    )
    hs.run_round(
        replay,
        controller,
        controller,
        corruption="none",
        focus="none",
        deterministic=True,
        button_names=["ATTACK"],
        skip_frames=4,
        rng=Mock(),
        stats=stats,
    )
    assert (
        stats.outcome == "invalid" and not stats.hider_survived and stats.frag_diff == 0
    )
    assert hs.summarize_condition([stats]) == {"episodes": 0, "invalid": 1}


@pytest.fixture
def hs_worker(paper_envs, monkeypatch):
    """Run the real recipe and recovery path with a scripted worker connection."""
    from types import SimpleNamespace
    from unittest.mock import Mock

    worker = SimpleNamespace(
        events=[],
        fail_next=None,
        fail_after_command=set(),
        dead_spawn=False,
        timeout=False,
    )

    def spawn(core):
        generation = core.debug_status()["recovery_count"]
        conn = Mock()
        core._parent_conn = conn

        def receive():
            request = conn.send.call_args.args[0]
            cmd = request["cmd"]
            worker.events.append((generation, request.get("command", cmd)))
            if cmd == "command" and generation in worker.fail_after_command:
                worker.fail_next = "reset"
            if cmd in ("command", "close"):
                return {"status": "ok"}
            if not worker.dead_spawn and worker.fail_next == cmd:
                worker.fail_next = None
                raise EOFError("worker exited")
            dead = worker.dead_spawn
            worker.dead_spawn = False
            infos = {
                a: dict(_hs_info(dead=int(dead)), POSITION_X=0, POSITION_Y=1, USER60=0)
                for a in core.possible_agents
            }
            return dict(
                status="ok",
                infos=infos,
                rewards=dict.fromkeys(infos, 0.0),
                terminations=dict.fromkeys(infos, False),
                truncations=dict.fromkeys(infos, worker.timeout),
            )

        conn.recv.side_effect = receive

    monkeypatch.setattr(
        paper_envs.VizdoomParallelEnv, "_spawn_agent_worker_process", spawn
    )
    worker.env = paper_envs.make(
        scenario="multi_duel_hide_and_seek", available_buttons=[Button.ATTACK]
    )
    try:
        yield worker
    finally:
        worker.env.close()


def test_reset_recovery_flag_clears_on_next_reset(hs_worker):
    hs_worker.fail_next = "reset"
    for expected in (True, False):
        _, infos = hs_worker.env.reset()
        assert all(info["recovery"] is expected for info in infos.values())


def test_torchrl_recovery_info_stays_in_spec(hs_worker):
    pz = pytest.importorskip("torchrl.envs.libs.pettingzoo")
    adapter = pz.PettingZooWrapper(
        env=hs_worker.env,
        group_map=pz.MarlGroupMapType.ALL_IN_ONE_GROUP,
        return_state=False,
    )
    try:
        group = next(iter(adapter.group_map))

        def check(td, recovered):
            info = td[group, "info"]
            assert "reset_info" not in info and "_hidden_reset" not in info
            assert info["recovery"].reshape(-1).tolist() == [float(recovered)] * 2

        reset = adapter.reset()
        check(reset, False)
        ordinary = adapter.rand_step(reset)["next"]
        check(ordinary, False)
        assert not ordinary["done"].any()
        hs_worker.fail_next = "step"
        recovered = adapter.rand_step(ordinary)["next"]
        check(recovered, True)
        assert recovered["truncated"].all()
        assert not recovered[group, "reward"].any()
        assert (recovered[group, "info", "hide_and_seek_outcome_code"] == 6).all()
        check(adapter.reset(), False)
    finally:
        adapter.close()


@pytest.mark.parametrize("codes", [[3, 6], [6], [3]])
def test_training_excludes_invalid_hide_and_seek_rounds(paper_envs, codes):
    torch = pytest.importorskip("torch")
    pytest.importorskip("benchmarl")
    from tensordict import TensorDict

    from experiments.marl.training import WandbLoggingWrapper

    logger = object.__new__(WandbLoggingWrapper)
    logger.group_map = {"agents": ["agent_0", "agent_1"]}
    logger.task_name = "multi_duel_hide_and_seek"
    logger._skip_frames = 4
    logger._ticrate = 35
    rollouts = []
    for code in codes:
        length = 2 if code == 3 else 7
        rollout = TensorDict({}, batch_size=[length])
        rollout["next", "agents", "reward"] = torch.zeros(length, 2, 1)
        outcome = torch.zeros(length, 2)
        outcome[-1] = code
        rollout["next", "agents", "info", "hide_and_seek_outcome_code"] = outcome
        rollout["next", "agents", "info", "hide_and_seek_rocket_shots"] = (
            torch.full_like(outcome, 3 if code == 3 else 99)
        )
        rollouts.append(rollout)
    metrics = logger._evaluation_metrics(rollouts)
    prefix = "eval/hide_and_seek/"
    assert metrics[prefix + "invalid_fraction"] == codes.count(6) / len(codes)
    if 3 in codes:
        assert metrics[prefix + "episodes"] == 1
        assert metrics[prefix + "escape_rate"] == 1
        assert metrics[prefix + "hider_survival_time_seconds_mean"] == pytest.approx(
            8 / 35
        )
        assert metrics[prefix + "diagnostics/shooter_rocket_shots_mean"] == 3
    else:
        assert {key for key in metrics if key.startswith(prefix)} == {
            prefix + "invalid_fraction"
        }


@pytest.mark.parametrize("unstable", [False, True])
def test_turret_restored_before_scoring_after_reset_recovery(hs_worker, unstable):
    from unittest.mock import Mock

    from experiments import hide_and_seek_validity as hs

    hs_worker.timeout = True
    hs_worker.dead_spawn = True
    # Fail the second reset, inside the recipe's dead-spawn retry.
    attempts = hs.MAX_RESET_RECOVERY_RETRIES + 1
    hs_worker.fail_after_command = set(range(attempts)) if unstable else {0}
    controller = Mock()
    controller.act.return_value = 0
    controller.entropy.return_value = None
    stats = hs.HSEpisodeStats(
        1, "turret", "turret:4000", "noop", "none", "none", "deterministic", 42, 0
    )
    hs.run_round(
        hs_worker.env,
        controller,
        controller,
        corruption="none",
        focus="none",
        deterministic=True,
        button_names=["ATTACK"],
        skip_frames=4,
        rng=Mock(),
        stats=stats,
    )
    command = "puke 10 4000"
    assert hs_worker.events[:3] == [(0, command), (0, "reset"), (0, "reset")]
    if unstable:
        assert not stats.valid and stats.outcome == "invalid"
        controller.act.assert_not_called()
        assert [g for g, event in hs_worker.events if event == command] == list(
            range(attempts)
        )
        assert hs_worker.env.debug_status()["recovery_count"] == attempts
    else:
        assert stats.valid and stats.outcome == "hider_escape"
        assert hs_worker.events[-3:] == [(1, command), (1, "reset"), (1, "step")]
