"""Boundary, contract, and round-trip checks for paper_repro/."""

import ast
import json
import os
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[1]
PAPER_REPRO_DIR = REPO_ROOT / "paper_repro"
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

# Exact Appendix Table (tab:ma_hparams) expectations for paper_repro/train.sh.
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
    """Extract all --flag names accepted by paper_repro/pettingzoo_learning.py."""
    source = (REPO_ROOT / "paper_repro/pettingzoo_learning.py").read_text(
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


def test_pettingzoo_wrapper_does_not_import_paper_repro_or_moved_evals():
    """Core wrapper must stay independent of paper code, moved modules, and heavy ML deps."""
    for path in _iter_python_files(PETTINGZOO_DIR):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    leaf = alias.name.rsplit(".", 1)[-1]
                    assert top != "paper_repro", f"{path} imports {alias.name}"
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
                    assert top != "paper_repro", f"{path} imports from {node.module}"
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


def test_examples_and_paper_repro_import_hygiene():
    """Examples must not import paper_repro or bare pettingzoo_wrapper; paper_repro uses vizdoom.pettingzoo_wrapper."""
    for path in _iter_python_files(EXAMPLES_DIR):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".", 1)[0]
                    assert top != "paper_repro", f"{path} imports {alias.name}"
                    assert (
                        top != "pettingzoo_wrapper"
                    ), f"{path} uses bare import {alias.name}; use vizdoom.pettingzoo_wrapper"
            elif isinstance(node, ast.ImportFrom) and node.module:
                top = node.module.split(".", 1)[0]
                assert top != "paper_repro", f"{path} imports from {node.module}"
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


@pytest.mark.parametrize("scenario", sorted(PAPER_HPARAMS))
def test_train_script_matches_paper_table_and_cli_flags(scenario):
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
    lines = [line.strip() for line in result.stdout.splitlines() if line.strip()]
    assert len(lines) == 2

    known_flags = _known_training_flags()
    expected = PAPER_HPARAMS[scenario]
    for seed, line in zip(("42", "43"), lines):
        tokens = shlex.split(line)
        assert "-m" in tokens and "paper_repro.pettingzoo_learning" in tokens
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
    from paper_repro.wad import build_multi_duel_hide_and_seek_wad as builder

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
    from paper_repro import duel_validity_eval as duel_eval
    from paper_repro import evaluate_simple_tag_audio as tag_eval
    from paper_repro import simple_communication_eval as comm_eval

    duel_args = duel_eval.build_parser().parse_args(["dummy_exp"])
    assert duel_args.episodes == 200
    assert duel_args.every == 0
    assert duel_args.last == 1
    assert duel_args.modes == ["deterministic"]
    with pytest.raises(SystemExit):
        duel_eval.build_parser().parse_args(["dummy_exp", "--device", "cuda"])

    comm_args = comm_eval.build_parser().parse_args(["exp", "--output-dir", "out"])
    assert comm_args.episodes == 200
    assert comm_args.calibration_episodes == 100
    assert comm_args.modes == ["deterministic"]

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
    """Scripts documented as `python paper_repro/<file>.py` work without -m."""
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
    from paper_repro.aggregate_multiagent_5seed import load_duel_seed, load_hns_seed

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


def test_bot_eval_defaults_schedule_and_profile_path(monkeypatch):
    monkeypatch.syspath_prepend(str(REPO_ROOT))
    from paper_repro.marl.bot_eval_duel import resolve_profile_path
    from paper_repro.marl.bot_eval_types import (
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
    from paper_repro.marl.bot_eval_types import EpisodeResult
    from paper_repro.marl.human_policy_duel import (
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
    from paper_repro.marl.oracle_base import BaseOracle
    from paper_repro.marl.oracle_health_gathering import HealthGatheringOracle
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
    from paper_repro.marl.bot_eval_policy import (
        _normalize_loaded_task,
        _remap_legacy_class,
    )

    assert _remap_legacy_class(
        "pettingzoo_wrapper.bot_eval_types", "BotEvalConfig"
    ) == (
        "paper_repro.marl.bot_eval_types",
        "BotEvalConfig",
    )
    assert _remap_legacy_class(
        "vizdoom.pettingzoo_wrapper.audio_visual_models", "AudioVisualCnnConfig"
    ) == ("paper_repro.marl.audio_visual_models", "AudioVisualCnnConfig")
    assert _remap_legacy_class(
        "examples.python.pettingzoo_learning", "VizdoomTask"
    ) == (
        "paper_repro.marl.training",
        "VizdoomTask",
    )
    assert _remap_legacy_class("__main__", "ByteObsCnnConfig") == (
        "paper_repro.marl.training",
        "ByteObsCnnConfig",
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
    from paper_repro import evaluate_simple_tag_audio as tag_eval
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
            "paper_repro.marl.bot_eval_policy.load_bot_eval_experiment",
            lambda _ckpt, _e=fake_exp: _e,
        )
        bundle = tag_eval.load_bundle("dummy.pt", device="cpu")
        assert bundle["continuous"] is expected_continuous


@pytest.mark.parametrize(
    "cmd",
    [
        [sys.executable, "-m", "paper_repro.pettingzoo_learning", "--help"],
        [sys.executable, "-m", "paper_repro.duel_validity_eval", "--help"],
        [sys.executable, "-m", "paper_repro.simple_communication_eval", "--help"],
        [
            sys.executable,
            str(REPO_ROOT / "examples/python/pettingzoo_instance.py"),
            "--help",
        ],
        [
            sys.executable,
            str(REPO_ROOT / "examples/python/pettingzoo_learning.py"),
            "--help",
        ],
    ],
)
def test_module_and_example_cli_help_runs_cleanly(cmd):
    result = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode == 0, result.stderr


def test_pytorch_example_compute_gae_stops_bootstrap_at_done(monkeypatch):
    torch = pytest.importorskip("torch")
    monkeypatch.syspath_prepend(str(REPO_ROOT / "examples/python"))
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


def test_pettingzoo_wrapper_subpackage_layer_boundaries():
    """Enforce one-way DAG: modalities -> core -> wrappers -> scenarios -> __init__."""
    forbidden_targets = {
        "modalities": frozenset({"core", "wrappers", "scenarios"}),
        "core": frozenset({"wrappers", "scenarios"}),
        "wrappers": frozenset({"modalities", "scenarios"}),
    }
    prefix = "vizdoom.pettingzoo_wrapper."
    for layer, banned in forbidden_targets.items():
        layer_dir = PETTINGZOO_DIR / layer
        assert layer_dir.is_dir(), f"Expected subpackage directory {layer_dir}"
        for path in _iter_python_files(layer_dir):
            tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
            for node in ast.walk(tree):
                modules: list[str] = []
                if isinstance(node, ast.Import):
                    modules.extend(alias.name for alias in node.names)
                elif isinstance(node, ast.ImportFrom) and node.module:
                    modules.append(node.module)
                for mod in modules:
                    if mod.startswith(prefix):
                        target = mod[len(prefix) :].split(".", 1)[0]
                        assert target not in banned, (
                            f"Architecture boundary violation: {path.relative_to(REPO_ROOT)} "
                            f"(layer '{layer}') must not import '{mod}' (layer '{target}')"
                        )
