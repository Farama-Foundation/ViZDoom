"""
Evaluation for self-play. Output:
1. a cross-play table: policy vs no-op, vs uniform random, vs itself, vs the previous checkpoint and vs the built-in bots (easy/medium/hard);
2. a blind ablation (frozen reset frame / frames of the same episode in shuffled order) against the random opponent - a policy that uses vision must collapse;
3. line-of-sight / yaw-error / aim metrics from the ACS globals exported by the scenario (USER54/55 alive, USER57/58 LOS, USER59/60 yaw error), per-button rates and rockets fired;

into `validity_eval/summary.json`, `validity_eval/report.md`, per-episode `validity_eval/episodes.jsonl`.

python -m paper_repro.duel_validity_eval <path_to_checkpoint.pt>
"""

from __future__ import annotations

import argparse
import json
import math
import os
import random
import shutil
import sys
import tempfile
import time
import traceback
from collections import Counter
from collections.abc import Mapping, Sequence
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
from multiprocessing import get_context
from pathlib import Path
from typing import Any

import numpy as np

from vizdoom.pettingzoo_wrapper.base_env_common import TRAINING_RESPAWN_DELAY
from vizdoom.pettingzoo_wrapper.bot_eval_types import (
    BotEvalConfig,
    bootstrap_percentile_ci,
)

from .eval_utils import (
    checkpoint_step,
    close_reloaded_experiment,
    fmt_num,
    mean_or_none,
)


AGENTS = ("agent_0", "agent_1")
OPPONENTS = ("noop", "random", "self", "prev")
CORRUPTIONS = ("none", "frozen", "shuffled")
BOT_TIERS = ("easy", "medium", "hard")
MODES = ("stochastic", "deterministic")
# Extra game variables the evaluation needs on top of the scenario cfg
EXTRA_GAME_VARIABLES = ("POSITION_X", "POSITION_Y", "ANGLE", "DEAD")
DIAGNOSTIC_USER_VARIABLES = tuple(f"USER{i}" for i in (54, 55, 57, 58, 59, 60))
EVAL_BASE_PORT = 47000
EVAL_PORT_STRIDE = 100


def resolve_checkpoints(path: str | Path) -> list[Path]:
    root = Path(path).expanduser().resolve()
    if root.is_file():
        return [root]
    if (root / "checkpoints").is_dir():
        candidates = [root]
    else:
        candidates = sorted(
            child for child in root.iterdir() if (child / "checkpoints").is_dir()
        )
    if not candidates:
        raise FileNotFoundError(f"no experiment folder with checkpoints under {root}")
    if len(candidates) > 1:
        # save_folder with several experiments: take the most recent one
        candidates.sort(key=lambda folder: folder.stat().st_mtime)
        print(
            f"[ValidityEval] {len(candidates)} experiments under {root}, "
            f"evaluating the newest: {candidates[-1].name}"
        )
    folder = candidates[-1]
    checkpoints = sorted(
        (folder / "checkpoints").glob("checkpoint_*.pt"), key=checkpoint_step
    )
    if not checkpoints:
        raise FileNotFoundError(f"no checkpoint_*.pt in {folder / 'checkpoints'}")
    return checkpoints


def select_checkpoints(
    checkpoints: Sequence[Path], every: int, last_n: int
) -> list[Path]:
    """Keep every `every`-th checkpoint (from the end) and always the last `last_n`."""
    if last_n <= 0:
        last_n = 1
    selected = set(checkpoints[-last_n:])
    if every > 0:
        for index in range(len(checkpoints) - 1, -1, -every):
            selected.add(checkpoints[index])
    return sorted(selected, key=checkpoint_step)


@dataclass
class PolicyBundle:
    checkpoint: Path
    step: int
    scenario: str
    buttons: tuple
    button_names: tuple[str, ...]
    skip_frames: int
    frame_stack: int
    resolution: str
    run_id: str | None
    adapters: dict[int, Any]


def load_policy_bundle(checkpoint: Path, device: str = "cpu") -> PolicyBundle:
    from vizdoom.pettingzoo_wrapper.bot_eval_policy import (
        TorchRLPolicyAdapter,
        load_bot_eval_experiment,
    )

    experiment = load_bot_eval_experiment(checkpoint)
    group = next(iter(experiment.group_map))
    config = experiment.task.config
    # The eval env stacks frames itself (frame_stack of the task), so the adapter must not stack again
    adapters = {
        index: TorchRLPolicyAdapter(
            experiment.group_policies[group],
            group_name=group,
            agent_index=index,
            agent_count=len(experiment.group_map[group]),
            frame_stack=1,
            device=device,
        )
        for index in range(len(experiment.group_map[group]))
    }
    close_reloaded_experiment(experiment)
    buttons = tuple(experiment.task.action_buttons)
    return PolicyBundle(
        checkpoint=checkpoint,
        step=checkpoint_step(checkpoint),
        scenario=str(config["scenario"]),
        buttons=buttons,
        button_names=tuple(button.name for button in buttons),
        skip_frames=int(config.get("skip_frames", 1)),
        frame_stack=int(config.get("frame_stack", 1)),
        resolution=str(config.get("resolution", "160X120")),
        run_id=config.get("run_id"),
        adapters=adapters,
    )


@dataclass
class EpisodeStats:
    checkpoint_step: int
    opponent: str
    corruption: str
    mode: str
    seed: int
    episode: int
    steps: int = 0
    frags: float = 0.0
    deaths: float = 0.0
    opp_frags: float = 0.0
    opp_deaths: float = 0.0
    damage_made: float = 0.0
    damage_taken: float = 0.0
    reward: float | None = 0.0
    opp_reward: float | None = 0.0
    rockets_fired: int | None = 0
    # mean entropy (nats) of the policy's action distribution over the episode
    policy_entropy: float | None = None
    policy_entropy_ratio: float | None = None  # entropy / ln(num_actions)
    button_rates: dict[str, float] = field(default_factory=dict)
    opp_button_rates: dict[str, float] = field(default_factory=dict)
    both_alive_steps: int = 0
    los_fraction: float | None = None
    yaw_error_mean_deg: float | None = None
    yaw_error_median_deg: float | None = None
    aim_within_10deg_fraction: float | None = None
    opp_los_fraction: float | None = None
    opp_yaw_error_mean_deg: float | None = None
    respawn_delays_tics: list[int] = field(default_factory=list)
    spawn_points: list[list[int]] = field(default_factory=list)
    same_side_spawns: int = 0
    start_same_side: bool = False
    duration_seconds: float = 0.0
    valid: bool = True
    error: str | None = None

    @property
    def frag_diff(self) -> float:
        return float(self.frags - self.opp_frags)

    def to_dict(self) -> dict[str, Any]:
        payload = asdict(self)
        payload["frag_diff"] = self.frag_diff
        return payload


class _Opponent:
    """agent_1 controller"""

    def __init__(
        self, kind: str, n_buttons: int, adapter: Any | None, rng: random.Random
    ):
        self.kind = kind
        self.n_actions = 1 << n_buttons
        self.adapter = adapter
        self.rng = rng

    def reset(self, seed: int) -> None:
        if self.adapter is not None:
            self.adapter.reset(seed)

    def act(self, observation: np.ndarray, deterministic: bool) -> int:
        if self.kind == "noop":
            return 0
        if self.kind == "random":
            return self.rng.randrange(self.n_actions)
        assert self.adapter is not None
        return int(self.adapter.act(observation, deterministic=deterministic)[0])


def _bits(action: int, n_buttons: int) -> np.ndarray:
    return np.array(
        [(int(action) >> index) & 1 for index in range(n_buttons)], dtype=np.float64
    )


def _side(info: Mapping[str, Any]) -> int:
    return 1 if float(info["POSITION_Y"]) > 0 else -1


def run_duel_episode(
    env,
    policy: Any,
    opponent: _Opponent,
    *,
    corruption: str,
    deterministic: bool,
    button_names: Sequence[str],
    skip_frames: int,
    rng: random.Random,
    stats: EpisodeStats,
) -> EpisodeStats:
    n_buttons = len(button_names)
    started = time.monotonic()
    obs, infos = env.reset()
    policy.reset(stats.seed)
    opponent.reset(stats.seed + 1)

    i0, i1 = infos[AGENTS[0]], infos[AGENTS[1]]
    base = {
        agent: {
            key: float(infos[agent][key])
            for key in ("FRAGCOUNT", "DEATHCOUNT", "DAMAGECOUNT", "DAMAGE_TAKEN")
        }
        for agent in AGENTS
    }
    stats.start_same_side = _side(i0) == _side(i1)
    stats.spawn_points.append(
        [int(round(i0["POSITION_X"])), int(round(i0["POSITION_Y"]))]
    )

    frozen = obs[AGENTS[0]].copy()
    seen_frames: list[np.ndarray] = [frozen]
    counts0 = np.zeros(n_buttons)
    counts1 = np.zeros(n_buttons)
    los: list[float] = []
    yaw: list[float] = []
    opp_los: list[float] = []
    opp_yaw: list[float] = []
    entropies: list[float] = []
    dead_since: int | None = None
    prev = {agent: dict(infos[agent]) for agent in AGENTS}
    step = 0
    done = False
    while not done:
        if corruption == "none":
            o0 = obs[AGENTS[0]]
        elif corruption == "frozen":
            o0 = frozen
        elif corruption == "shuffled":
            # a real frame of this episode, but uncorrelated with the current state
            o0 = seen_frames[rng.randrange(len(seen_frames))]
        else:
            raise ValueError(corruption)
        a0 = int(policy.act(o0, deterministic=deterministic)[0])
        entropy = policy.last_entropy() if hasattr(policy, "last_entropy") else None
        if entropy is not None:
            entropies.append(entropy)
        a1 = opponent.act(obs[AGENTS[1]], deterministic)
        counts0 += _bits(a0, n_buttons)
        counts1 += _bits(a1, n_buttons)
        obs, rewards, terms, truncs, infos = env.step({AGENTS[0]: a0, AGENTS[1]: a1})
        step += 1
        if corruption == "shuffled" and len(seen_frames) < 4096:
            seen_frames.append(obs[AGENTS[0]].copy())
        stats.reward += float(rewards[AGENTS[0]])
        stats.opp_reward += float(rewards[AGENTS[1]])

        i0, i1 = infos[AGENTS[0]], infos[AGENTS[1]]
        p0 = prev[AGENTS[0]]
        # rockets fired: ammo decrements while alive (respawn frame excluded)
        if not p0["DEAD"] and not i0["DEAD"]:
            drop = float(p0["SELECTED_WEAPON_AMMO"]) - float(i0["SELECTED_WEAPON_AMMO"])
            if drop > 0:
                stats.rockets_fired += int(drop)
        if not p0["DEAD"] and i0["DEAD"]:
            dead_since = step
        if p0["DEAD"] and not i0["DEAD"]:
            if dead_since is not None:
                stats.respawn_delays_tics.append((step - dead_since) * skip_frames)
            dead_since = None
            stats.spawn_points.append(
                [int(round(i0["POSITION_X"])), int(round(i0["POSITION_Y"]))]
            )
            if not i1["DEAD"] and _side(i0) == _side(i1):
                stats.same_side_spawns += 1
        if i0.get("USER54", 0) and i0.get("USER55", 0):
            los.append(float(i0["USER57"]))
            yaw.append(float(i0["USER59"]) / 1000.0)
            opp_los.append(float(i0["USER58"]))
            opp_yaw.append(float(i0["USER60"]) / 1000.0)
        prev = {agent: dict(infos[agent]) for agent in AGENTS}
        done = all(terms.values()) or all(truncs.values())

    i0, i1 = infos[AGENTS[0]], infos[AGENTS[1]]
    stats.steps = step
    stats.frags = float(i0["FRAGCOUNT"]) - base[AGENTS[0]]["FRAGCOUNT"]
    stats.deaths = float(i0["DEATHCOUNT"]) - base[AGENTS[0]]["DEATHCOUNT"]
    stats.damage_made = float(i0["DAMAGECOUNT"]) - base[AGENTS[0]]["DAMAGECOUNT"]
    stats.damage_taken = float(i0["DAMAGE_TAKEN"]) - base[AGENTS[0]]["DAMAGE_TAKEN"]
    stats.opp_frags = float(i1["FRAGCOUNT"]) - base[AGENTS[1]]["FRAGCOUNT"]
    stats.opp_deaths = float(i1["DEATHCOUNT"]) - base[AGENTS[1]]["DEATHCOUNT"]
    stats.button_rates = {
        name: float(c / max(step, 1)) for name, c in zip(button_names, counts0)
    }
    stats.opp_button_rates = {
        name: float(c / max(step, 1)) for name, c in zip(button_names, counts1)
    }
    stats.both_alive_steps = len(los)
    if los:
        stats.los_fraction = float(np.mean(los))
        stats.yaw_error_mean_deg = float(np.mean(yaw))
        stats.yaw_error_median_deg = float(np.median(yaw))
        stats.aim_within_10deg_fraction = float(np.mean(np.asarray(yaw) < 10.0))
        stats.opp_los_fraction = float(np.mean(opp_los))
        stats.opp_yaw_error_mean_deg = float(np.mean(opp_yaw))
    if entropies:
        stats.policy_entropy = float(np.mean(entropies))
        stats.policy_entropy_ratio = stats.policy_entropy / math.log(1 << n_buttons)
    stats.duration_seconds = time.monotonic() - started
    return stats


@dataclass(frozen=True)
class Job:
    index: int
    checkpoint: str
    prev_checkpoint: str | None
    opponent: str  # noop | random | self | prev | bots
    corruption: str
    mode: str
    episodes: int
    seed: int
    scenario_config: str | None
    tiers: tuple[str, ...] = BOT_TIERS


_WORKER_LOCK = None
_WORKER_THREADS = 1
_BUNDLE_CACHE: dict[str, PolicyBundle] = {}


def _canonical_module():
    """This module under its import name (`<package>.duel_validity_eval`).

    Under `python -m paper_repro.duel_validity_eval` this file runs as
    `__main__` (and is re-imported as `__mp_main__` in spawned workers), while
    `hide_and_seek_validity` imports `load_cached_bundle` from the *package*
    module - a second module object with its own `_WORKER_LOCK`/`_BUNDLE_CACHE`.
    Worker-side state must therefore live in (and pool tasks must reference)
    the canonical module, otherwise the reload lock is silently never held.
    """
    spec = globals().get("__spec__")
    name = getattr(spec, "name", None) or __name__
    if name in ("__main__", "__mp_main__"):
        name = f"{__package__}.duel_validity_eval" if __package__ else __name__
    import importlib

    return importlib.import_module(name)


def allowed_cpu_count() -> int:
    try:
        return max(1, len(os.sched_getaffinity(0)))  # type: ignore[attr-defined]
    except (AttributeError, OSError):
        return max(1, os.cpu_count() or 1)


def _worker_init(lock, threads: int) -> None:
    global _WORKER_LOCK, _WORKER_THREADS
    _WORKER_LOCK = lock
    _WORKER_THREADS = int(threads)
    canonical = _canonical_module()
    canonical._WORKER_LOCK = lock
    canonical._WORKER_THREADS = int(threads)
    import torch

    torch.set_num_threads(max(1, int(threads)))


def load_cached_bundle(checkpoint: str) -> PolicyBundle:
    bundle = _BUNDLE_CACHE.get(checkpoint)
    if bundle is None:
        # Experiment.reload_from_file spins up real ViZDoom hosts on the task's
        # default ports, so loads must not overlap between workers.
        if _WORKER_LOCK is not None:
            with _WORKER_LOCK:
                bundle = load_policy_bundle(Path(checkpoint))
        else:
            bundle = load_policy_bundle(Path(checkpoint))
        while len(_BUNDLE_CACHE) >= 2:
            _BUNDLE_CACHE.pop(next(iter(_BUNDLE_CACHE)))
        _BUNDLE_CACHE[checkpoint] = bundle
    return bundle


def scenario_config_path(scenario: str, explicit: str | None) -> Path:
    if explicit:
        return Path(explicit).expanduser().resolve()
    import vizdoom as vzd

    packaged = Path(vzd.__file__).with_name("scenarios") / f"{scenario}.cfg"
    if packaged.is_file():
        return packaged
    return (
        Path(__file__).resolve().parents[1] / "scenarios" / f"{scenario}.cfg"
    ).resolve()


def write_eval_config(scenario_config: Path, target_dir: Path) -> Path:
    """Copy of the scenario cfg (+ its wad, ViZDoom resolves the wad relative to
    the cfg directory even for absolute paths) with the extra game variables."""
    lines = []
    for raw in scenario_config.read_text(encoding="utf-8").splitlines():
        key = raw.split("#", 1)[0].split("=", 1)[0].strip().lower().replace("_", "")
        if key == "doomscenariopath":
            wad = raw.split("=", 1)[1].split("#", 1)[0].strip()
            wad_path = Path(wad)
            if not wad_path.is_absolute():
                wad_path = (scenario_config.parent / wad_path).resolve()
            shutil.copy(wad_path, target_dir / wad_path.name)
            raw = f"doom_scenario_path = {wad_path.name}"
        lines.append(raw)
    lines.append("")
    lines.append("# added by duel_validity_eval")
    lines.append(
        "available_game_variables += { "
        + " ".join(
            EXTRA_GAME_VARIABLES + ("SELECTED_WEAPON_AMMO",) + DIAGNOSTIC_USER_VARIABLES
        )
        + " }"
    )
    target = target_dir / f"{scenario_config.stem}_validity_eval.cfg"
    target.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return target


def _run_bot_job(job: Job, bundle: PolicyBundle) -> list[EpisodeStats]:
    from vizdoom.pettingzoo_wrapper.bot_eval_duel import BotDuelEvaluator

    config = BotEvalConfig(
        scenario=bundle.scenario,
        scenario_config=job.scenario_config,
        resolution=bundle.resolution,
        skip_frames=bundle.skip_frames,
        respawn_delay=TRAINING_RESPAWN_DELAY,
        seed=job.seed,
    )
    evaluator = BotDuelEvaluator(config)
    # bot eval feeds raw frames, so this adapter has to stack itself
    from vizdoom.pettingzoo_wrapper.bot_eval_policy import TorchRLPolicyAdapter

    adapter = bundle.adapters[0]
    policy = TorchRLPolicyAdapter(
        adapter.policy,
        group_name=adapter.group_name,
        agent_index=0,
        agent_count=adapter.agent_count,
        frame_stack=bundle.frame_stack,
        device=adapter.device,
    )
    results: list[EpisodeStats] = []
    for tier in job.tiers:
        for episode in range(job.episodes):
            seed = job.seed + 1000 * BOT_TIERS.index(tier) + episode
            stats = EpisodeStats(
                checkpoint_step=bundle.step,
                opponent=f"bot_{tier}",
                corruption="none",
                mode=job.mode,
                seed=seed,
                episode=episode,
                # not measured by BotDuelEvaluator
                reward=None,
                opp_reward=None,
                rockets_fired=None,
            )
            run = evaluator.run_episode(
                seed=seed,
                tier=tier,
                policy=policy,
                deterministic=(job.mode == "deterministic"),
            )
            result = run.result
            stats.valid = result.valid
            stats.error = result.invalid_reason
            stats.duration_seconds = float(result.duration_seconds or 0.0)
            if result.valid:
                stats.steps = int(result.policy_steps or 0)
                stats.frags = float(result.learner_frags or 0)
                stats.opp_frags = float(result.bot_frags or 0)
                stats.deaths = float(result.learner_deaths or 0)
                stats.damage_made = float(result.learner_damage_made or 0.0)
                stats.damage_taken = float(result.learner_damage_taken or 0.0)
            results.append(stats)
    return results


def run_job(job: Job) -> tuple[Job, list[EpisodeStats], str | None]:
    """Executed in a worker process."""
    # `python -m` imports this module twice (as __main__ and by name),
    # so an isinstance check against Job fails in workers
    from .hide_and_seek_validity import HSJob

    if isinstance(job, HSJob):
        from .hide_and_seek_validity import run_job as run_hide_and_seek_job

        return run_hide_and_seek_job(job)
    try:
        bundle = load_cached_bundle(job.checkpoint)
        if job.opponent == "bots":
            return job, _run_bot_job(job, bundle), None

        from vizdoom.pettingzoo_wrapper import make

        rng = random.Random(job.seed)
        opponent_adapter = None
        if job.opponent == "self":
            opponent_adapter = bundle.adapters[1]
        elif job.opponent == "prev":
            if job.prev_checkpoint is None:
                return job, [], None
            opponent_adapter = load_cached_bundle(job.prev_checkpoint).adapters[1]
        opponent = _Opponent(job.opponent, len(bundle.buttons), opponent_adapter, rng)

        tmp_dir = Path(tempfile.mkdtemp(prefix="duel_validity_eval_"))
        cfg = write_eval_config(
            scenario_config_path(bundle.scenario, job.scenario_config), tmp_dir
        )
        port = EVAL_BASE_PORT + (job.index * EVAL_PORT_STRIDE) % (
            65000 - EVAL_BASE_PORT
        )
        env = make(
            scenario=bundle.scenario,
            config_file=str(cfg),
            num_agents=2,
            resolution=bundle.resolution,
            skip_frames=bundle.skip_frames,
            frame_stack=bundle.frame_stack,
            seed=job.seed,
            enable_video=False,
            port=port,
            available_buttons=bundle.buttons,
        )
        results: list[EpisodeStats] = []
        try:
            for episode in range(job.episodes):
                stats = EpisodeStats(
                    checkpoint_step=bundle.step,
                    opponent=job.opponent,
                    corruption=job.corruption,
                    mode=job.mode,
                    seed=job.seed + episode,
                    episode=episode,
                )
                try:
                    run_duel_episode(
                        env,
                        bundle.adapters[0],
                        opponent,
                        corruption=job.corruption,
                        deterministic=(job.mode == "deterministic"),
                        button_names=bundle.button_names,
                        skip_frames=bundle.skip_frames,
                        rng=rng,
                        stats=stats,
                    )
                except Exception as exc:  # keep the other episodes
                    stats.valid = False
                    stats.error = f"{type(exc).__name__}: {exc}"[:300]
                results.append(stats)
        finally:
            try:
                env.close()
            except Exception:
                pass
            shutil.rmtree(tmp_dir, ignore_errors=True)
        return job, results, None
    except Exception:
        return job, [], traceback.format_exc()


def _mean(values: Sequence[float | None]) -> float | None:
    return mean_or_none(
        v
        for v in values
        if v is not None and not (isinstance(v, float) and math.isnan(v))
    )


def _sem(values: Sequence[float]) -> float | None:
    values = [float(v) for v in values if v is not None]
    if len(values) < 2:
        return 0.0 if values else None
    return float(np.std(values, ddof=1) / math.sqrt(len(values)))


def summarize_condition(episodes: Sequence[EpisodeStats], seed: int) -> dict[str, Any]:
    valid = [e for e in episodes if e.valid]
    n = len(valid)
    if n == 0:
        return {"episodes": 0, "invalid": len(episodes)}
    diffs = [e.frag_diff for e in valid]
    ci_low, ci_high = (
        bootstrap_percentile_ci(diffs, seed=seed) if n > 1 else (diffs[0], diffs[0])
    )
    button_names = list(valid[0].button_rates)
    summary: dict[str, Any] = {
        "episodes": n,
        "invalid": len(episodes) - n,
        "frags": _mean([e.frags for e in valid]),
        "deaths": _mean([e.deaths for e in valid]),
        "opp_frags": _mean([e.opp_frags for e in valid]),
        "frag_diff": _mean(diffs),
        "frag_diff_sem": _sem(diffs),
        "frag_diff_ci_low": float(ci_low),
        "frag_diff_ci_high": float(ci_high),
        "win_rate": float(np.mean([d > 0 for d in diffs])),
        "loss_rate": float(np.mean([d < 0 for d in diffs])),
        "damage_made": _mean([e.damage_made for e in valid]),
        "damage_taken": _mean([e.damage_taken for e in valid]),
        "reward": _mean([e.reward for e in valid]),
        "rockets_fired": _mean([e.rockets_fired for e in valid]),
        "policy_entropy": _mean([e.policy_entropy for e in valid]),
        "policy_entropy_ratio": _mean([e.policy_entropy_ratio for e in valid]),
        "los_fraction": _mean([e.los_fraction for e in valid]),
        "yaw_error_mean_deg": _mean([e.yaw_error_mean_deg for e in valid]),
        "yaw_error_median_deg": _mean([e.yaw_error_median_deg for e in valid]),
        "aim_within_10deg_fraction": _mean(
            [e.aim_within_10deg_fraction for e in valid]
        ),
        "opp_los_fraction": _mean([e.opp_los_fraction for e in valid]),
        "opp_yaw_error_mean_deg": _mean([e.opp_yaw_error_mean_deg for e in valid]),
        "button_rates": {
            name: _mean([e.button_rates.get(name) for e in valid])
            for name in button_names
        },
        "respawn_delay_tics_min": (
            min(d for e in valid for d in e.respawn_delays_tics)
            if any(e.respawn_delays_tics for e in valid)
            else None
        ),
        "respawn_delay_tics_mean": _mean(
            [d for e in valid for d in e.respawn_delays_tics]
        ),
        "respawns": int(sum(len(e.respawn_delays_tics) for e in valid)),
        "spawns": int(sum(len(e.spawn_points) for e in valid)),
        "distinct_spawn_points": len({tuple(p) for e in valid for p in e.spawn_points}),
        "same_side_spawns": int(sum(e.same_side_spawns for e in valid)),
        "start_same_side": int(sum(e.start_same_side for e in valid)),
        "seconds_per_episode": _mean([e.duration_seconds for e in valid]),
    }
    return summary


def _key(opponent: str, corruption: str) -> str:
    return opponent if corruption == "none" else f"{opponent}[{corruption}]"


def aggregate(
    episodes: Sequence[EpisodeStats], seed: int
) -> dict[int, dict[str, dict[str, dict[str, Any]]]]:
    """-> {step: {mode: {condition: summary}}}"""
    grouped: dict[tuple[int, str, str], list[EpisodeStats]] = {}
    for e in episodes:
        grouped.setdefault(
            (e.checkpoint_step, e.mode, _key(e.opponent, e.corruption)), []
        ).append(e)
    table: dict[int, dict[str, dict[str, dict[str, Any]]]] = {}
    for (step, mode, condition), items in grouped.items():
        table.setdefault(step, {}).setdefault(mode, {})[condition] = (
            summarize_condition(items, seed=seed + step % 10_000)
        )
    return table


def render_report(
    table: Mapping[int, Mapping[str, Mapping[str, Mapping[str, Any]]]],
    meta: Mapping[str, Any],
) -> str:
    lines = [
        f"# Duel validity evaluation: {meta.get('run_id') or meta.get('experiment')}",
        "",
        f"checkpoints: {', '.join(str(s) for s in sorted(table))} | episodes/condition: {meta['episodes']} "
        f"| modes: {', '.join(meta['modes'])} | scenario: {meta.get('scenario')} | "
        f"respawn delay: {meta['respawn_delay_seconds']} s",
        "",
    ]
    for step in sorted(table):
        for mode, conditions in table[step].items():
            lines.append(f"## checkpoint {step} ({mode})")
            lines.append("")
            lines.append(
                "| opponent | n | frags | deaths | frag diff (±sem) | 95% CI | win | dmg made | dmg taken | "
                "reward | fired | LOS | yaw err° | aim<10° | H/Hmax | button rates |"
            )
            lines.append("|---|" + "---|" * 15)
            for condition in sorted(conditions, key=_condition_order):
                s = conditions[condition]
                if not s.get("episodes"):
                    lines.append(
                        f"| {condition} | 0 | invalid: {s.get('invalid')} |" + " |" * 13
                    )
                    continue
                rates = " ".join(
                    f"{k.lower()}={fmt_num(v)}"
                    for k, v in (s.get("button_rates") or {}).items()
                )
                lines.append(
                    f"| {condition} | {s['episodes']} | {fmt_num(s['frags'], 1)} | {fmt_num(s['deaths'], 1)} | "
                    f"{fmt_num(s['frag_diff'])} ± {fmt_num(s['frag_diff_sem'])} | "
                    f"[{fmt_num(s['frag_diff_ci_low'], 1)}, {fmt_num(s['frag_diff_ci_high'], 1)}] | "
                    f"{fmt_num(s['win_rate'])} | {fmt_num(s['damage_made'], 0)} | {fmt_num(s['damage_taken'], 0)} | "
                    f"{fmt_num(s['reward'])} | {fmt_num(s['rockets_fired'], 0)} | {fmt_num(s['los_fraction'])} | "
                    f"{fmt_num(s['yaw_error_mean_deg'], 1)} | {fmt_num(s['aim_within_10deg_fraction'])} | "
                    f"{fmt_num(s['policy_entropy_ratio'])} | {rates} |"
                )
            lines.append("")
    return "\n".join(lines)


def _condition_order(condition: str) -> tuple[int, str]:
    order = ["noop", "random", "prev", "self", "bot_easy", "bot_medium", "bot_hard"]
    base = condition.split("[", 1)[0]
    return (order.index(base) if base in order else len(order), condition)


def build_jobs(
    checkpoints: Sequence[Path],
    *,
    episodes: int,
    modes: Sequence[str],
    seed: int,
    scenario_config: str | None,
    blind_every_checkpoint: bool,
    bots: bool,
    opponents: Sequence[str],
    corruptions: Sequence[str],
) -> list[Job]:
    jobs: list[Job] = []
    last = checkpoints[-1]
    for index, checkpoint in enumerate(checkpoints):
        prev = str(checkpoints[index - 1]) if index > 0 else None
        for mode in modes:
            for opponent in opponents:
                if opponent == "prev" and prev is None:
                    continue
                jobs.append(
                    Job(
                        index=len(jobs),
                        checkpoint=str(checkpoint),
                        prev_checkpoint=prev,
                        opponent=opponent,
                        corruption="none",
                        mode=mode,
                        episodes=episodes,
                        seed=seed + 100 * len(jobs),
                        scenario_config=scenario_config,
                    )
                )
            if (checkpoint == last or blind_every_checkpoint) and "random" in opponents:
                for corruption in corruptions:
                    if corruption == "none":
                        continue
                    jobs.append(
                        Job(
                            index=len(jobs),
                            checkpoint=str(checkpoint),
                            prev_checkpoint=prev,
                            opponent="random",
                            corruption=corruption,
                            mode=mode,
                            episodes=episodes,
                            seed=seed + 100 * len(jobs),
                            scenario_config=scenario_config,
                        )
                    )
            if bots:
                jobs.append(
                    Job(
                        index=len(jobs),
                        checkpoint=str(checkpoint),
                        prev_checkpoint=prev,
                        opponent="bots",
                        corruption="none",
                        mode=mode,
                        episodes=episodes,
                        seed=seed + 100 * len(jobs),
                        scenario_config=scenario_config,
                    )
                )
    return jobs


def chunk_jobs(jobs: Sequence[Any], workers: int) -> list[list[Any]]:
    """Split jobs into chunks, no span checkpoints"""
    if not jobs:
        return []
    target = max(1, len(jobs) // max(1, workers * 3))
    chunks: list[list[Any]] = []
    current: list[Any] = []
    for job in jobs:
        if current and (
            job.checkpoint != current[-1].checkpoint or len(current) >= target
        ):
            chunks.append(current)
            current = []
        current.append(job)
    if current:
        chunks.append(current)
    return chunks


def run_job_chunk(jobs: Sequence[Any]) -> list[tuple[Any, list[Any], str | None]]:
    """Run the jobs of one chunk"""
    return [run_job(job) for job in jobs]


def run_jobs(
    jobs: Sequence[Job],
    workers: int,
    errors: list[str] | None = None,
    on_result: Any | None = None,
) -> list[EpisodeStats]:
    """Run all jobs; tracebacks of jobs that crashed are appended to `errors`."""
    episodes: list[EpisodeStats] = []
    started = time.monotonic()

    def collect(job, results, error):
        _report_job(job, results, error, started)
        if error and errors is not None:
            errors.append(error)
        episodes.extend(results)
        if on_result is not None:
            on_result(job, results)

    if workers <= 1:
        _worker_init(None, allowed_cpu_count())
        for job in jobs:
            _, results, error = run_job(job)
            collect(job, results, error)
        return episodes

    # Pool tasks reference the canonical module so the initializer's globals (lock, cache) are the ones every code path in the worker sees.
    canonical = _canonical_module()
    context = get_context("spawn")
    lock = context.Lock()
    threads = max(1, allowed_cpu_count() // workers)
    with ProcessPoolExecutor(
        max_workers=workers,
        mp_context=context,
        initializer=canonical._worker_init,
        initargs=(lock, threads),
    ) as pool:
        futures = [
            pool.submit(canonical.run_job_chunk, chunk)
            for chunk in chunk_jobs(jobs, workers)
        ]
        for future in as_completed(futures):
            for job, results, error in future.result():
                collect(job, results, error)
    return episodes


def _report_job(
    job: Job, results: Sequence[EpisodeStats], error: str | None, started: float
) -> None:
    elapsed = time.monotonic() - started
    condition = getattr(job, "condition", None) or _key(job.opponent, job.corruption)
    label = f"ckpt={checkpoint_step(Path(job.checkpoint))} {job.mode} {condition}"
    if error:
        print(f"[ValidityEval {elapsed:7.0f}s] {label}: FAILED\n{error}", flush=True)
        return
    valid = [r for r in results if r.valid]
    if not valid:
        print(
            f"[ValidityEval {elapsed:7.0f}s] {label}: no valid episodes ({len(results)} attempted)",
            flush=True,
        )
        return
    by_opp = Counter(r.opponent for r in valid)
    detail = " ".join(
        f"{opp}: fd={np.mean([r.frag_diff for r in valid if r.opponent == opp]):+.2f}"
        for opp in by_opp
    )
    seconds = sum(float(getattr(r, "duration_seconds", 0.0) or 0.0) for r in valid)
    print(
        f"[ValidityEval {elapsed:7.0f}s] {label}: {len(valid)} episodes, {detail} "
        f"({seconds:.0f}s)",
        flush=True,
    )


HIDE_AND_SEEK_SCENARIO = "multi_duel_hide_and_seek"


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "path", help="checkpoint .pt, experiment folder or BenchMARL save_folder"
    )
    parser.add_argument(
        "--episodes",
        type=int,
        default=200,
        help="episodes per (checkpoint, opponent, mode)",
    )
    parser.add_argument(
        "--workers", type=int, default=max(1, min(8, (os.cpu_count() or 2) // 2))
    )
    parser.add_argument("--modes", nargs="+", choices=MODES, default=["deterministic"])
    parser.add_argument(
        "--opponents", nargs="+", choices=OPPONENTS, default=list(OPPONENTS)
    )
    parser.add_argument(
        "--corruptions",
        nargs="+",
        choices=CORRUPTIONS[1:],
        default=list(CORRUPTIONS[1:]),
    )
    parser.add_argument(
        "--no-bots",
        dest="bots",
        action="store_false",
        help="skip the easy/medium/hard bot duels",
    )
    parser.add_argument(
        "--every",
        type=int,
        default=0,
        help="evaluate every k-th checkpoint counted from the last (0 = only --last)",
    )
    parser.add_argument(
        "--last", type=int, default=1, help="always evaluate the last N checkpoints"
    )
    parser.add_argument(
        "--blind_every_checkpoint",
        action="store_true",
        help="blind ablation for all checkpoints, not only the last",
    )
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument(
        "--scenario_config", default=None, help="override the scenario .cfg"
    )
    parser.add_argument(
        "--output_dir", default=None, help="default: <experiment_folder>/validity_eval"
    )
    parser.add_argument(
        "--scenario",
        default=None,
        help="override the scenario read from config.pkl (selects the job set)",
    )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    checkpoints = resolve_checkpoints(args.path)
    checkpoints = select_checkpoints(checkpoints, args.every, args.last)
    experiment_folder = checkpoints[-1].parent.parent
    output_dir = (
        Path(args.output_dir)
        if args.output_dir
        else experiment_folder / "validity_eval"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    print(
        f"[ValidityEval] checkpoints: {[checkpoint_step(c) for c in checkpoints]}",
        flush=True,
    )
    if args.scenario:
        scenario, run_id = args.scenario, None
    else:
        bundle = load_policy_bundle(checkpoints[-1])
        scenario, run_id = bundle.scenario, bundle.run_id
    hide_and_seek = scenario == HIDE_AND_SEEK_SCENARIO
    from . import hide_and_seek_validity as hs

    if hide_and_seek:
        print(
            "[ValidityEval] asymmetric scenario: role-aware job set "
            "(shooter = agent_0, hider = agent_1, ACS turret rows)",
            flush=True,
        )
        jobs = hs.build_jobs(
            checkpoints,
            episodes=args.episodes,
            modes=args.modes,
            seed=args.seed,
            scenario_config=args.scenario_config,
            blind_every_checkpoint=args.blind_every_checkpoint,
            corruptions=args.corruptions,
        )
    else:
        jobs = build_jobs(
            checkpoints,
            episodes=args.episodes,
            modes=args.modes,
            seed=args.seed,
            scenario_config=args.scenario_config,
            blind_every_checkpoint=args.blind_every_checkpoint,
            bots=args.bots,
            opponents=args.opponents,
            corruptions=args.corruptions,
        )
    print(
        f"[ValidityEval] {len(jobs)} jobs, {args.workers} workers, "
        f"{allowed_cpu_count()} allowed CPUs",
        flush=True,
    )
    started = time.monotonic()
    job_errors: list[str] = []
    episodes_path = output_dir / "episodes.jsonl"
    with episodes_path.open("w", encoding="utf-8") as handle:

        def persist(job, results):
            for e in results:
                handle.write(json.dumps(e.to_dict(), sort_keys=True) + "\n")
            handle.flush()

        episodes = run_jobs(jobs, args.workers, job_errors, on_result=persist)
    if not any(e.valid for e in episodes):
        print(
            f"[ValidityEval] no valid episodes, nothing to report "
            f"({len(job_errors)}/{len(jobs)} jobs crashed)",
            file=sys.stderr,
        )
        if job_errors:
            first = job_errors[0].strip().splitlines()[-1]
            print(f"[ValidityEval] first job error: {first}", file=sys.stderr)
        return 1

    if hide_and_seek:
        table = hs.aggregate(episodes)
        render = hs.render_report
    else:
        table = aggregate(episodes, seed=args.seed)
        render = render_report

    meta = {
        "experiment": experiment_folder.name,
        "run_id": run_id,
        "scenario": scenario,
        "checkpoints": [checkpoint_step(c) for c in checkpoints],
        "episodes": args.episodes,
        "modes": list(args.modes),
        "seed": args.seed,
        "respawn_delay_seconds": TRAINING_RESPAWN_DELAY,
        "elapsed_seconds": time.monotonic() - started,
        "job_errors": len(job_errors),
    }
    summary = {"meta": meta, "table": {str(k): v for k, v in table.items()}}
    (output_dir / "summary.json").write_text(
        json.dumps(summary, indent=2, sort_keys=True), encoding="utf-8"
    )
    report = render(table, meta)
    (output_dir / "report.md").write_text(report, encoding="utf-8")
    print(report, flush=True)
    print(f"[ValidityEval] wrote {output_dir}", flush=True)

    if job_errors:
        print(
            f"[ValidityEval] {len(job_errors)}/{len(jobs)} jobs crashed; "
            "partial report written",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
