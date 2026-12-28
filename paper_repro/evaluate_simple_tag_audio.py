"""Frozen-prey audio ablation and held-out evaluator for Simple Tag Audio.

Each condition uses matched episode seeds and a fresh seeded environment.
``muted`` zeros hunter audio; ``shuffled`` samples past hunter audio stacks from
the same episode; ``blind`` zeros hunter RGB with audio intact; ``blind_muted``
zeros both. The frozen prey policy always receives all agents' intact inputs.
Exits non-zero if any episode is invalid/censored or if intact audio is silent.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np


if __package__ in (None, ""):
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from paper_repro.eval_utils import close_reloaded_experiment  # noqa: E402


AGENTS = tuple(f"agent_{i}" for i in range(4))
HUNTERS = AGENTS[:3]
PREY = AGENTS[3]
DEFAULT_ABLATIONS = ("intact", "muted", "shuffled")
ABLATIONS = (*DEFAULT_ABLATIONS, "blind", "blind_muted")
MODES = ("deterministic", "sampled")


def validate_observation(observation):
    if not isinstance(observation, dict) or set(observation) != {
        "observation",
        "audio",
    }:
        raise ValueError(
            "expected separate observation/audio fields; packed checkpoints are incompatible"
        )
    for field, channels in (("observation", 3), ("audio", 2)):
        value = observation[field]
        if (
            not isinstance(value, np.ndarray)
            or value.dtype != np.uint8
            or value.ndim != 3
            or not all(value.shape)
            or value.shape[-1] % channels
        ):
            raise ValueError(f"expected uint8 HWC {field} frame stacks")
    if observation["observation"].shape[-1] // 3 != observation["audio"].shape[-1] // 2:
        raise ValueError("RGB/audio frame stack mismatch")


class PastAudioBank:
    def __init__(self, seed, capacity=256):
        self.rng = np.random.default_rng(seed)
        self.entries = deque(maxlen=capacity)

    def variants(self, observations, ablations=ABLATIONS):
        for obs in observations.values():
            validate_observation(obs)
        result = {
            mode: {
                agent: {key: value.copy() for key, value in obs.items()}
                for agent, obs in observations.items()
            }
            for mode in ablations
        }
        donors = {}
        for agent in HUNTERS:
            if "muted" in result:
                result["muted"][agent]["audio"][...] = 0
            if "blind" in result:
                result["blind"][agent]["observation"][...] = 0
            if "blind_muted" in result:
                for value in result["blind_muted"][agent].values():
                    value[...] = 0
            if "shuffled" not in result:
                continue
            if self.entries:
                donor_id, audio = self.entries[
                    int(self.rng.integers(len(self.entries)))
                ]
                if audio.shape != observations[agent]["audio"].shape:
                    raise ValueError("donor stack shape mismatch")
                result["shuffled"][agent]["audio"][...] = audio
                donors[agent] = donor_id
            else:
                donors[agent] = None
        return result, donors

    def append(self, observations, step):
        for agent in HUNTERS:
            obs = observations[agent]
            validate_observation(obs)
            self.entries.append((f"{step}:{agent}", obs["audio"].copy()))


def poses(infos):
    return {
        agent: {
            "x": float(infos[agent]["POSITION_X"]),
            "y": float(infos[agent]["POSITION_Y"]),
            "angle": float(infos[agent]["ANGLE"]),
        }
        for agent in AGENTS
    }


def pose_match(first, second, tol=1e-2):
    return all(
        abs(first[a][k] - second[a][k]) <= tol
        for a in AGENTS
        for k in ("x", "y", "angle")
    )


def load_bundle(checkpoint, device="cpu"):
    from paper_repro.marl.bot_eval_policy import load_bot_eval_experiment

    experiment = load_bot_eval_experiment(checkpoint)
    try:
        config = dict(experiment.task.config)
        group = next(iter(experiment.group_map))
        if list(experiment.group_map[group]) != list(AGENTS):
            raise ValueError(f"unexpected agent order: {experiment.group_map[group]}")
        policy = copy.deepcopy(experiment.policy).to(device).eval()
        for param in policy.parameters():
            param.requires_grad_(False)
        action_spec = experiment.task.action_spec(experiment.test_env)[group, "action"]
        buttons = tuple(experiment.task.action_buttons)
        if config.get("scenario") != "simple_tag_audio":
            raise ValueError(f"expected simple_tag_audio, got {config.get('scenario')}")
        return {
            "policy": policy,
            "group": group,
            "config": config,
            "buttons": buttons,
            "continuous": bool(action_spec.dtype.is_floating_point),
            "device": str(device),
        }
    finally:
        close_reloaded_experiment(experiment)


def group_observation(observations, group, device="cpu"):
    import torch
    from tensordict import TensorDict

    for obs in observations.values():
        validate_observation(obs)
    tensors = {
        field: torch.stack(
            [
                torch.from_numpy(observations[a][field]).to(
                    device=device, dtype=torch.float32
                )
                / 255.0
                for a in AGENTS
            ]
        ).unsqueeze(0)
        for field in ("observation", "audio")
    }
    return TensorDict({group: TensorDict(tensors, batch_size=[1, 4])}, batch_size=[1])


def group_action(bundle, observations, deterministic, seed):
    import torch
    from torchrl.envs.utils import ExplorationType, set_exploration_type

    td = group_observation(observations, bundle["group"], device=bundle["device"])
    mode = ExplorationType.DETERMINISTIC if deterministic else ExplorationType.RANDOM
    with torch.no_grad(), set_exploration_type(mode):
        torch.manual_seed(seed)
        if bundle["device"].startswith("cuda") and torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
        out = bundle["policy"](td)
    raw = out[bundle["group"], "action"][0].detach().cpu().numpy()
    actions = {
        a: raw[i].astype(np.float32) if bundle["continuous"] else int(raw[i])
        for i, a in enumerate(AGENTS)
    }
    return actions


def load_start_manifest(path, seeds):
    manifest_path = Path(path).resolve()
    data = json.loads(manifest_path.read_text())
    starts = {}
    for seed in seeds:
        entry = data["starts"].get(str(seed))
        if entry is None:
            raise ValueError(f"Missing seed {seed} in {manifest_path}")
        config_file = (manifest_path.parent / entry["config_file"]).resolve()
        wad_file = (manifest_path.parent / entry["wad_file"]).resolve()
        if not config_file.is_file() or not wad_file.is_file():
            raise FileNotFoundError(f"Missing held-out assets for seed {seed}")
        if config_file.name != "simple_tag_audio.cfg":
            raise ValueError(f"Expected simple_tag_audio.cfg, got {config_file}")
        digest = hashlib.sha256(wad_file.read_bytes()).hexdigest()
        if digest != entry["wad_sha256"]:
            raise ValueError(f"WAD hash mismatch for seed {seed}: {wad_file}")
        starts[seed] = {
            "arena_size": int(data["arena_size"]),
            "config_file": config_file,
            "wad_sha256": digest,
            "expected_poses": entry["expected_poses"],
        }
    return starts


def verify_heldout_start(expected, actual):
    for agent, want in expected.items():
        got = actual[agent]
        dx = abs(got["x"] - want["x"])
        dy = abs(got["y"] - want["y"])
        angle_err = abs((got["angle"] - want["angle"] + 180.0) % 360.0 - 180.0)
        if dx > 2.0 or dy > 2.0 or angle_err > 1.0:
            raise ValueError(
                f"Held-out pose mismatch for {agent}: expected {want}, got {got}"
            )


def make_env(bundle, seed, base_port, config_file=None):
    import vizdoom as vzd
    from vizdoom.pettingzoo_wrapper import make

    cfg = bundle["config"]
    config_path = Path(config_file or Path(vzd.scenarios_path) / "simple_tag_audio.cfg")
    return make(
        scenario="simple_tag_audio",
        config_file=str(config_path),
        num_agents=int(cfg["num_agents"]),
        resolution=cfg["resolution"],
        timeout=cfg.get("timeout"),
        frame_stack=int(cfg["frame_stack"]),
        skip_frames=int(cfg["skip_frames"]),
        netmode=int(cfg["netmode"]),
        ticrate=cfg["ticrate"],
        seed=seed,
        port=base_port,
        async_mode=bool(cfg.get("async_mode", False)),
        available_buttons=bundle["buttons"],
        continuous_actions=bundle["continuous"],
        extra_game_variables=(
            vzd.GameVariable.POSITION_X,
            vzd.GameVariable.POSITION_Y,
            vzd.GameVariable.ANGLE,
        ),
    )


def write_row(stream, row):
    stream.write(json.dumps(row, allow_nan=False) + "\n")
    stream.flush()


def run_episode(hunter, prey, args, identity, references):
    started = time.perf_counter()
    seed = identity["seed"]
    row = dict(
        identity,
        valid=False,
        status="invalid",
        steps=0,
        audio_active_steps=0,
        warmup_fallbacks=0,
    )
    bank = PastAudioBank(seed)
    env = None
    try:
        random.seed(seed)
        np.random.seed(seed)
        start = getattr(args, "starts", {}).get(seed)
        if start is None:
            env = make_env(hunter, seed, args.base_port)
        else:
            env = make_env(hunter, seed, args.base_port, start["config_file"])
            row.update(
                arena_size=start["arena_size"],
                start_wad_sha256=start["wad_sha256"],
                expected_poses=start["expected_poses"],
            )
        observations, infos = env.reset(seed=seed)
        initial = poses(infos)
        row["initial_poses"] = initial
        if start is not None:
            verify_heldout_start(start["expected_poses"], initial)
            row["heldout_start_verified"] = True
        row["initial_pose_hash"] = hashlib.sha256(
            json.dumps(initial, sort_keys=True).encode()
        ).hexdigest()
        reference = references.get(seed)
        row["pose_match"] = (
            None if reference is None else pose_match(reference, initial)
        )
        references.setdefault(seed, initial)
        if row["pose_match"] is False:
            raise ValueError("initial poses differ from same-seed reference")
        returns = dict.fromkeys(AGENTS, 0.0)
        step = 0
        while True:
            outcome = int(infos[PREY]["tag_outcome_code"])
            done = outcome != 0 or not env.agents
            if any(int(observations[a]["audio"][..., -2:].max()) > 0 for a in HUNTERS):
                row["audio_active_steps"] += 1
            if done or (args.max_steps is not None and step >= args.max_steps):
                row.update(
                    steps=step,
                    outcome=outcome,
                    returns=returns,
                    round_seconds=float(infos[PREY]["tag_round_seconds"]),
                )
                if outcome in (1, 2):
                    row.update(valid=True, status="complete", caught=outcome == 1)
                elif not done:
                    row.update(status="censored", error="max_steps smoke limit")
                else:
                    row.update(error="unexpected end or hidden reset")
                break
            check_ablations = tuple(
                dict.fromkeys((identity["ablation"], *DEFAULT_ABLATIONS))
            )
            variants, donors = bank.variants(observations, check_ablations)
            rgb_equal = all(
                np.array_equal(observations[a]["observation"], v[a]["observation"])
                for mode, v in variants.items()
                if mode in DEFAULT_ABLATIONS
                for a in AGENTS
            )
            prey_equal = all(
                np.array_equal(observations[PREY][field], v[PREY][field])
                for v in variants.values()
                for field in ("observation", "audio")
            )
            blind_audio_equal = (
                all(
                    np.array_equal(
                        observations[a]["audio"],
                        variants["blind"][a]["audio"],
                    )
                    for a in HUNTERS
                )
                if "blind" in variants
                else True
            )
            if not rgb_equal or not prey_equal or not blind_audio_equal:
                raise AssertionError("ablation violated RGB/audio/prey invariants")
            actions = group_action(
                hunter,
                variants[identity["ablation"]],
                identity["mode"] == "deterministic",
                seed + step,
            )
            prey_actions = group_action(prey, observations, True, seed + step)
            actions[PREY] = prey_actions[PREY]
            if identity["ablation"] == "shuffled":
                row["warmup_fallbacks"] += sum(
                    donor is None for donor in donors.values()
                )
            bank.append(observations, step)
            observations, rewards, _, _, infos = env.step(actions)
            for agent, reward in rewards.items():
                returns[agent] += float(reward)
            step += 1
            row["steps"] = step
    except Exception as exc:
        row["error"] = f"{type(exc).__name__}: {exc}"
    finally:
        if env is not None:
            try:
                env.close()
            except Exception as exc:
                row.update(valid=False, status="invalid", error=f"close failed: {exc}")
        row["wall_seconds"] = time.perf_counter() - started
    return row


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--hunter-checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--prey-checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new output directory, unique per shard",
    )
    parser.add_argument("--base-port", type=int, default=24000)
    parser.add_argument("--seed", type=int, default=10000)
    parser.add_argument(
        "--start-manifest",
        type=Path,
        help="held-out per-seed WAD/config manifest; verifies exact intended starts",
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--modes", choices=MODES, nargs="+", default=["deterministic"])
    parser.add_argument(
        "--ablations", choices=ABLATIONS, nargs="+", default=list(ABLATIONS)
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="policy inference device (auto, cuda, cpu)",
    )
    args = parser.parse_args(argv)
    if args.episodes <= 0 or (args.max_steps is not None and args.max_steps <= 0):
        parser.error("episodes and max-steps must be positive")
    if (
        not 1024 <= args.base_port <= 65000
        or not 0 <= args.seed < 2**31 - args.episodes
    ):
        parser.error("invalid base port or seed range")
    return args


def checkpoint_path(path, experiment):
    if path.is_file():
        return path.resolve()
    candidate = experiment / path
    if not candidate.is_file():
        candidate = experiment / "checkpoints" / path
    if not candidate.is_file():
        raise FileNotFoundError(path)
    return candidate.resolve()


def summarize_condition_rows(checkpoint, mode, ablation, rows):
    valid = [r for r in rows if r["valid"]]
    audio_active = sum(int(r.get("audio_active_steps", 0)) for r in valid)
    return {
        "hunter_checkpoint": str(checkpoint),
        "mode": mode,
        "ablation": ablation,
        "completed": len(valid),
        "invalid": sum(r["status"] == "invalid" for r in rows),
        "censored": sum(r["status"] == "censored" for r in rows),
        "audio_active_steps": audio_active,
        "pose_verified": sum(r.get("pose_match") is True for r in rows),
        "catch_rate": (sum(r["caught"] for r in valid) / len(valid) if valid else None),
        "mean_round_seconds": (
            float(np.mean([r["round_seconds"] for r in valid])) if valid else None
        ),
        "warmup_fallbacks": sum(r["warmup_fallbacks"] for r in rows),
    }


def has_eval_failure(summaries):
    """Return True if any condition had invalid/censored episodes or silent audio."""
    return any(
        s["invalid"] > 0
        or s["censored"] > 0
        or s["completed"] == 0
        or s["audio_active_steps"] <= 0
        for s in summaries
    )


def main(argv=None):
    args = parse_args(argv)
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    torch.set_num_threads(1)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    prey_path = checkpoint_path(args.prey_checkpoint, args.experiment)
    hunter_paths = [checkpoint_path(p, args.experiment) for p in args.hunter_checkpoint]
    args.output.mkdir(parents=True, exist_ok=False)
    metadata = {
        "arguments": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k != "hunter_checkpoint"
        },
        "hunter_checkpoints": [str(p) for p in hunter_paths],
        "prey_checkpoint": str(prey_path),
    }
    (args.output / "metadata.json").write_text(json.dumps(metadata, indent=2))
    args.starts = (
        load_start_manifest(
            args.start_manifest, range(args.seed, args.seed + args.episodes)
        )
        if args.start_manifest
        else {}
    )
    prey = load_bundle(prey_path, device=args.device)
    references = {}
    summaries = []
    with (args.output / "episodes.jsonl").open("w") as episodes:
        for checkpoint in hunter_paths:
            hunter = load_bundle(checkpoint, device=args.device)
            for key in (
                "scenario",
                "resolution",
                "frame_stack",
                "skip_frames",
                "num_agents",
                "netmode",
                "ticrate",
                "timeout",
            ):
                if hunter["config"].get(key) != prey["config"].get(key):
                    raise ValueError(f"hunter/prey config mismatch: {key}")
            if hunter["buttons"] != prey["buttons"]:
                raise ValueError("hunter/prey action buttons differ")
            if hunter["continuous"] != prey["continuous"]:
                raise ValueError("hunter/prey action modes differ")
            for mode in args.modes:
                for ablation in args.ablations:
                    rows = []
                    for episode in range(args.episodes):
                        identity = {
                            "hunter_checkpoint": str(checkpoint),
                            "prey_checkpoint": str(prey_path),
                            "mode": mode,
                            "ablation": ablation,
                            "episode": episode,
                            "seed": args.seed + episode,
                        }
                        row = run_episode(hunter, prey, args, identity, references)
                        write_row(episodes, row)
                        print(
                            f"{checkpoint.name} {mode}/{ablation} "
                            f"episode {episode + 1}/{args.episodes} "
                            f"seed={row['seed']} status={row['status']} "
                            f"steps={row['steps']} wall_seconds={row['wall_seconds']:.2f}",
                            flush=True,
                        )
                        rows.append(row)
                    summaries.append(
                        summarize_condition_rows(checkpoint, mode, ablation, rows)
                    )
                    (args.output / "summary.json").write_text(
                        json.dumps(summaries, indent=2, allow_nan=False)
                    )
    if has_eval_failure(summaries):
        print(
            "Evaluation failed: invalid/censored episodes or silent audio detected.",
            file=sys.stderr,
        )
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
