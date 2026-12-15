"""Frozen-prey audio evaluation; imports the simulator/learning stack only in main.

Each condition uses the same episode seeds and a fresh seeded environment. RGB
is unchanged only by intact/muted/shuffled, not across closed-loop trajectories.
Optional blind zeros hunter RGB with audio intact; blind_muted zeros all hunter
channels. The frozen prey policy always receives ALL agents' intact inputs.
The shuffle bank is episode-local: sample uniformly from the last 256 *past*
hunter observations, copying both ears and the complete stack as one donor.
At the first observation only, an empty bank falls back to intact audio.
This control preserves marginal levels but is not guaranteed independent of pose.
Diagnostics cover every returned buffer (reset and terminal included), not just
approaches. Overlapping buffers are not independent samples, nor is mixed game
audio an isolated prey sound. Encoded STFT zeros mean <= -60 dBFS, not PCM silence.

Policies require separate observation/audio fields. Historical packed RGB/audio
checkpoints (including early fusion) are incompatible and must be retrained.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
import random
import sys
import time
from collections import deque
from pathlib import Path

import numpy as np


AGENTS = tuple(f"agent_{i}" for i in range(4))
HUNTERS = AGENTS[:3]
PREY = AGENTS[3]
DEFAULT_ABLATIONS = ("intact", "muted", "shuffled")
ABLATIONS = (*DEFAULT_ABLATIONS, "blind", "blind_muted")
MODES = ("sampled", "deterministic")
DISTANCE_EDGES = (0, 128, 256, 512, 1024, 2048, math.inf)
BEARING_EDGES = (-180, -135, -90, -45, 0, 45, 90, 135, 180)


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

    def variants(self, observations, ablations=DEFAULT_ABLATIONS):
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
        # Append only after ALL donors have been selected: no current-step donors.
        for agent in HUNTERS:
            obs = observations[agent]
            validate_observation(obs)
            self.entries.append((f"{step}:{agent}", obs["audio"].copy()))


def raw_metrics(buffer):
    if buffer is None:
        return {"raw_available": 0}
    pcm = np.asarray(buffer)
    if pcm.dtype != np.int16 or pcm.ndim != 2 or pcm.shape[1] != 2:
        raise ValueError("audio_buffer must be int16 (samples, 2)")
    if not len(pcm):
        return {"raw_available": 0}
    rms = np.sqrt(np.mean((pcm.astype(np.float64) / 32768.0) ** 2, axis=0))
    db = [20 * math.log10(x) if x > 0 else None for x in rms]
    return {
        "raw_available": 1,
        "raw_samples": len(pcm),
        "raw_nonzero_fraction": float(np.count_nonzero(pcm) / pcm.size),
        "raw_active": int(np.any(pcm)),
        "raw_rms_left": float(rms[0]),
        "raw_rms_right": float(rms[1]),
        "raw_dbfs_left": db[0],
        "raw_dbfs_right": db[1],
        "raw_ild_db_left_minus_right": (
            db[0] - db[1] if all(x is not None for x in db) else None
        ),
    }


def stft_metrics(observation):
    validate_observation(observation)
    # Only newest planes: count each returned buffer once, not every stacked copy.
    planes = observation["audio"][..., -2:].astype(np.float64)
    return {
        "stft_active": int(np.any(planes)),
        "stft_nonzero_fraction": float(np.count_nonzero(planes) / planes.size),
        "stft_peak_byte": float(planes.max()),
        "stft_left_nonzero_fraction": float(np.mean(planes[..., 0] > 0)),
        "stft_right_nonzero_fraction": float(np.mean(planes[..., 1] > 0)),
        "stft_ear_contrast_byte": float(np.mean(planes[..., 0] - planes[..., 1])),
    }


def poses(infos):
    result = {
        agent: [
            float(infos[agent][key]) for key in ("POSITION_X", "POSITION_Y", "ANGLE")
        ]
        for agent in AGENTS
    }
    if not np.isfinite(list(result.values())).all():
        raise ValueError("nonfinite pose")
    return result


def geometry(hunter_pose, prey_pose):
    dx, dy = np.asarray(prey_pose[:2]) - np.asarray(hunter_pose[:2])
    return (
        float(np.hypot(dx, dy)),
        (math.degrees(math.atan2(dy, dx)) - hunter_pose[2] + 180) % 360 - 180,
    )


def pose_match(reference, current):
    return all(np.allclose(reference[a], current[a], rtol=0, atol=1e-4) for a in AGENTS)


def bin_label(value, edges):
    index = min(
        len(edges) - 2, max(0, int(np.searchsorted(edges, value, side="right")) - 1)
    )
    return f"[{edges[index]},{edges[index + 1]})"


class BinnedMetrics:
    def __init__(self):
        self.bins = {}

    def add(self, distance, bearing, metrics):
        keys = (
            "all",
            "distance=" + bin_label(distance, DISTANCE_EDGES),
            "bearing=" + bin_label(bearing, BEARING_EDGES),
            "distance="
            + bin_label(distance, DISTANCE_EDGES)
            + ";bearing="
            + bin_label(bearing, BEARING_EDGES),
        )
        for key in keys:
            bucket = self.bins.setdefault(key, {"count": 0, "metrics": {}})
            bucket["count"] += 1
            for name, value in metrics.items():
                entry = bucket["metrics"].setdefault(name, {"count": 0, "sum": 0.0})
                if value is not None:
                    entry["count"] += 1
                    entry["sum"] += value

    def merge(self, other):
        for key, source in other.bins.items():
            target = self.bins.setdefault(key, {"count": 0, "metrics": {}})
            target["count"] += source["count"]
            for name, values in source["metrics"].items():
                entry = target["metrics"].setdefault(name, {"count": 0, "sum": 0.0})
                for field in ("count", "sum"):
                    entry[field] += values[field]

    def summary(self):
        result = copy.deepcopy(self.bins)
        for bucket in result.values():
            for values in bucket["metrics"].values():
                values["mean"] = (
                    values["sum"] / values["count"] if values["count"] else None
                )
        return result


def distribution_difference(intact, changed):
    if intact is None or changed is None:
        return {
            "available": False,
            "reason": "policy does not expose categorical logits",
        }
    a, b = np.asarray(intact, dtype=np.float64), np.asarray(changed, dtype=np.float64)

    def probabilities(x):
        exp = np.exp(x - x.max(axis=-1, keepdims=True))
        return exp / exp.sum(axis=-1, keepdims=True)

    p, q = probabilities(a), probabilities(b)
    return {
        "available": True,
        "intact_entropy": (
            -np.sum(p * np.log(np.maximum(p, 1e-300)), axis=-1)
        ).tolist(),
        "changed_entropy": (
            -np.sum(q * np.log(np.maximum(q, 1e-300)), axis=-1)
        ).tolist(),
        "total_variation": (0.5 * np.abs(p - q).sum(axis=-1)).tolist(),
        "centered_logit_max_abs": np.abs(
            (a - a.mean(axis=-1, keepdims=True)) - (b - b.mean(axis=-1, keepdims=True))
        )
        .max(axis=-1)
        .tolist(),
        "argmax_changed": (a.argmax(axis=-1) != b.argmax(axis=-1)).tolist(),
    }


def close_reload(experiment):
    collector = getattr(experiment, "collector", None)
    if collector is not None:
        collector.shutdown()
    seen = set()
    for name in ("rollout_env", "test_env"):
        env = getattr(experiment, name, None)
        if env is not None and id(env) not in seen:
            seen.add(id(env))
            try:
                env.close()
            except RuntimeError as exc:
                if "closed environment" not in str(exc):
                    raise


def load_bundle(checkpoint, device="cpu"):
    from vizdoom.pettingzoo_wrapper.bot_eval_policy import load_bot_eval_experiment

    experiment = load_bot_eval_experiment(checkpoint)
    try:
        config = copy.deepcopy(experiment.task.config)
        if config["scenario"] != "simple_tag_audio":
            raise ValueError("only simple_tag_audio is supported")
        groups = copy.deepcopy(experiment.group_map)
        if len(groups) != 1 or set(next(iter(groups.values()))) != set(AGENTS):
            raise ValueError("expected one four-agent policy group")
        group, agents = next(iter(groups.items()))
        policy = copy.deepcopy(experiment.group_policies[group]).to(device).eval()
        if set(policy.in_keys) != {(group, "observation"), (group, "audio")}:
            raise ValueError(
                f"expected stateless separate RGB/audio policy: {policy.in_keys}; "
                "packed checkpoints are incompatible"
            )
        spec = copy.deepcopy(experiment.test_env.full_action_spec[group, "action"]).to(
            "cpu"
        )
        return {
            "policy": policy,
            "device": str(device),
            "group": group,
            "agents": agents,
            "config": config,
            "spec": spec,
            "buttons": tuple(experiment.task.action_buttons),
        }
    finally:
        # Finish cleanup before loading the other checkpoint at the same reload port.
        close_reload(experiment)


def group_observation(agents, observations):
    if set(agents) != set(AGENTS) or len(agents) != 4:
        raise ValueError("policy must receive all four agents")
    for agent in agents:
        validate_observation(observations[agent])
    return {
        field: np.stack([observations[a][field] for a in agents])[None].astype(
            np.float32
        )
        / 255.0
        for field in ("observation", "audio")
    }


def group_action(bundle, observations, deterministic, seed):
    import torch
    from tensordict import TensorDict
    from torchrl.envs.utils import ExplorationType, set_exploration_type

    agents, group = bundle["agents"], bundle["group"]
    device = torch.device(bundle.get("device", "cpu"))
    td = TensorDict({}, batch_size=[1], device=device)
    for field, value in group_observation(agents, observations).items():
        td.set((group, field), torch.as_tensor(value, device=device))
    exploration = (
        ExplorationType.DETERMINISTIC if deterministic else ExplorationType.RANDOM
    )
    cuda_devices = [device.index or 0] if device.type == "cuda" else []
    with torch.random.fork_rng(
        devices=cuda_devices
    ), torch.no_grad(), set_exploration_type(exploration):
        torch.manual_seed(seed)
        output = bundle["policy"](td)
    action = bundle["spec"].to_numpy(output.get((group, "action")).detach().cpu())[0]
    actions = {}
    for i, agent in enumerate(agents):
        value = np.asarray(action[i])
        actions[agent] = int(value.item()) if value.size == 1 else value.tolist()
    logits = output.get((group, "logits"), None)
    if logits is not None:
        logits = logits.detach().cpu().numpy()[0]
        logits = np.stack([logits[agents.index(a)] for a in HUNTERS])
    return actions, logits


def load_start_manifest(path, seeds):
    path = Path(path).resolve()
    manifest = json.loads(path.read_text())
    starts = {}
    for seed in seeds:
        entry = dict(manifest["starts"][str(seed)])
        config = (path.parent / entry["config_file"]).resolve()
        if config.stem.lower() != "simple_tag_audio":
            raise ValueError(
                "held-out config must be named simple_tag_audio.cfg to enable audio"
            )
        wad = (path.parent / entry["wad_file"]).resolve()
        if hashlib.sha256(wad.read_bytes()).hexdigest() != entry["wad_sha256"]:
            raise ValueError(f"held-out WAD hash mismatch for seed {seed}")
        scenario_lines = [
            line.split("=", 1)[1].strip()
            for line in config.read_text().splitlines()
            if line.strip().startswith("doom_scenario_path")
        ]
        if (
            len(scenario_lines) != 1
            or (config.parent / scenario_lines[0]).resolve() != wad
        ):
            raise ValueError(f"held-out config does not select its WAD: {seed}")
        expected = entry["expected_poses"]
        if set(expected) != set(AGENTS) or any(
            np.asarray(p).shape != (3,) or not np.isfinite(p).all()
            for p in expected.values()
        ):
            raise ValueError("invalid held-out expected poses")
        entry.update(config_file=str(config), arena_size=manifest["arena_size"])
        starts[seed] = entry
    return starts


def verify_heldout_start(expected, current):
    if set(current) != set(AGENTS) or any(
        np.asarray(p).shape != (3,) or not np.isfinite(p).all()
        for p in current.values()
    ):
        raise ValueError("invalid held-out actual poses")
    for agent in AGENTS:
        xy_error = np.linalg.norm(np.asarray(expected[agent][:2]) - current[agent][:2])
        yaw_error = abs((expected[agent][2] - current[agent][2] + 180) % 360 - 180)
        if xy_error > 1 or yaw_error > 0.02:
            raise ValueError(f"held-out start mismatch for {agent}: {current[agent]}")


def make_env(bundle, seed, base_port, config_file=None):
    import vizdoom
    from vizdoom.pettingzoo_wrapper.base_pettingzoo_env import VizdoomParallelEnv
    from vizdoom.pettingzoo_wrapper.reward_wrappers import SimpleTagRewardWrapper

    cfg = bundle["config"]
    env = VizdoomParallelEnv(
        config_file=str(
            config_file
            or Path(vizdoom.__file__).parent / "scenarios/simple_tag_audio.cfg"
        ),
        num_agents=4,
        resolution=cfg["resolution"],
        timeout=cfg.get("timeout"),
        skip_frames=cfg["skip_frames"],
        frame_stack=cfg["frame_stack"],
        async_mode=False,
        host_address="127.0.0.1",
        port=base_port,
        netmode=cfg["netmode"],
        ticrate=cfg["ticrate"],
        seed=seed,
        render_mode=None,
        daemon=False,
        audio_diagnostics=True,
        available_buttons=bundle["buttons"],
    )
    return SimpleTagRewardWrapper(env)


def write_row(stream, row):
    stream.write(json.dumps(row, allow_nan=False) + "\n")
    stream.flush()


def run_episode(hunter, prey, args, identity, stream, references):
    started = time.perf_counter()
    seed = identity["seed"]
    row = dict(identity, valid=False, status="invalid", steps=0, warmup_fallbacks=0)
    bins = BinnedMetrics()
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
            current = poses(infos)
            outcome = int(infos[PREY]["tag_outcome_code"])
            done = outcome != 0 or not env.agents
            probe_ablations = tuple(
                dict.fromkeys((*DEFAULT_ABLATIONS, *args.ablations))
            )
            variants, donors = bank.variants(observations, probe_ablations)
            for agent in HUNTERS:
                distance, bearing = geometry(current[agent], current[PREY])
                if "audio_buffer" not in infos[agent]:
                    raise ValueError(
                        "audio diagnostics absent; rebuild the installed package"
                    )
                metrics = {
                    **raw_metrics(infos[agent]["audio_buffer"]),
                    **stft_metrics(observations[agent]),
                }
                bins.add(distance, bearing, metrics)
                write_row(
                    stream,
                    dict(
                        identity,
                        type="buffer",
                        step=step,
                        agent=agent,
                        terminal=done,
                        distance=distance,
                        bearing_deg=bearing,
                        pose=current[agent],
                        prey_pose=current[PREY],
                        **metrics,
                    ),
                )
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
                else None
            )
            if not rgb_equal or not prey_equal or blind_audio_equal is False:
                raise AssertionError("ablation violated RGB/audio/prey invariants")
            if step % args.probe_every == 0:
                probe = {
                    mode: group_action(hunter, obs, True, seed + step)[1]
                    for mode, obs in variants.items()
                }
                comparison = {
                    mode: distribution_difference(probe["intact"], probe[mode])
                    for mode in variants
                    if mode != "intact"
                }
                write_row(
                    stream,
                    dict(
                        identity,
                        type="same_observation",
                        step=step,
                        rgb_identical=rgb_equal,
                        rgb_identical_ablations=list(DEFAULT_ABLATIONS),
                        blind_audio_identical=blind_audio_equal,
                        prey_identical=prey_equal,
                        shuffled_donors=donors,
                        comparisons=comparison,
                    ),
                )
            actions, _ = group_action(
                hunter,
                variants[identity["ablation"]],
                identity["mode"] == "deterministic",
                seed + step,
            )
            # Frozen prey always receives ALL agents' intact observations, even if
            # the policy has inter-agent connections. Its action is deterministic.
            prey_actions, _ = group_action(prey, observations, True, seed + step)
            actions[PREY] = prey_actions[PREY]
            write_row(
                stream,
                dict(
                    identity,
                    type="actions",
                    step=step,
                    actions=actions,
                    shuffled_donors=donors,
                ),
            )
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
    return row, bins


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("experiment", type=Path)
    parser.add_argument("--hunter-checkpoint", type=Path, nargs="+", required=True)
    parser.add_argument("--prey-checkpoint", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument(
        "--output",
        type=Path,
        required=True,
        help="new output directory, unique per shard",
    )
    parser.add_argument("--base-port", type=int, default=24000)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument(
        "--start-manifest",
        type=Path,
        help="held-out per-seed WAD/config manifest; verifies exact intended starts",
    )
    parser.add_argument("--max-steps", type=int)
    parser.add_argument(
        "--probe-every",
        type=int,
        default=10,
        help="compare same-observation policies every N actions, starting at step 0",
    )
    parser.add_argument("--modes", choices=MODES, nargs="+", default=list(MODES))
    parser.add_argument(
        "--ablations", choices=ABLATIONS, nargs="+", default=list(DEFAULT_ABLATIONS)
    )
    parser.add_argument(
        "--pose-reference",
        type=Path,
        help="episodes.jsonl from baseline shard, for cross-shard pose verification",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="policy inference device (auto, cuda, cpu)",
    )
    args = parser.parse_args(argv)
    if args.probe_every <= 0:
        parser.error("probe-every must be positive")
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


def main(argv=None):
    args = parse_args(argv)
    # Needed for checkpoint classes pickled under the training script's __main__.
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    import torch

    torch.set_num_threads(1)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    prey_path = checkpoint_path(args.prey_checkpoint, args.experiment)
    hunter_paths = [checkpoint_path(p, args.experiment) for p in args.hunter_checkpoint]
    args.output.mkdir(parents=True, exist_ok=False)
    references = {}
    if args.pose_reference:
        with args.pose_reference.open() as stream:
            for line in stream:
                row = json.loads(line)
                if "initial_poses" in row:
                    seed = row["seed"]
                    if seed in references and not pose_match(
                        references[seed], row["initial_poses"]
                    ):
                        raise ValueError("pose reference itself contains mismatches")
                    references[seed] = row["initial_poses"]
    metadata = {
        "methodology": __doc__,
        "arguments": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k != "hunter_checkpoint"
        },
        "hunter_checkpoints": [str(p) for p in hunter_paths],
        "prey_checkpoint": str(prey_path),
        "probe_sampling": "same-observation comparisons at steps 0, N, 2N, ... (N=probe_every); buffers, actions and interventions every step",
        "pose_verification": "null means first reference only; compare shards via --pose-reference or initial_poses",
        "bins": "distance Doom units; bearing degrees positive counterclockwise from hunter yaw; left-minus-right ILD",
        "aggregation": "complete valid episodes only; null dBFS at silence and null ILD if either ear silent; metric counts exclude nulls",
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
    summaries = []
    with (args.output / "diagnostics.jsonl").open("w") as diagnostics, (
        args.output / "episodes.jsonl"
    ).open("w") as episodes:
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
            for mode in args.modes:
                for ablation in args.ablations:
                    aggregate = BinnedMetrics()
                    rows = []
                    for episode in range(args.episodes):
                        identity = dict(
                            hunter_checkpoint=str(checkpoint),
                            prey_checkpoint=str(prey_path),
                            mode=mode,
                            ablation=ablation,
                            episode=episode,
                            seed=args.seed + episode,
                        )
                        row, bins = run_episode(
                            hunter, prey, args, identity, diagnostics, references
                        )
                        write_row(episodes, row)
                        print(
                            f"{checkpoint.name} {mode}/{ablation} "
                            f"episode {episode + 1}/{args.episodes} "
                            f"seed={row['seed']} status={row['status']} "
                            f"steps={row['steps']} wall_seconds={row['wall_seconds']:.2f}",
                            flush=True,
                        )
                        rows.append(row)
                        if row["valid"]:
                            aggregate.merge(bins)
                    valid = [r for r in rows if r["valid"]]
                    summaries.append(
                        dict(
                            hunter_checkpoint=str(checkpoint),
                            mode=mode,
                            ablation=ablation,
                            completed=len(valid),
                            invalid=sum(r["status"] == "invalid" for r in rows),
                            censored=sum(r["status"] == "censored" for r in rows),
                            pose_verified=sum(
                                r.get("pose_match") is True for r in rows
                            ),
                            catch_rate=(
                                sum(r["caught"] for r in valid) / len(valid)
                                if valid
                                else None
                            ),
                            mean_round_seconds=(
                                float(np.mean([r["round_seconds"] for r in valid]))
                                if valid
                                else None
                            ),
                            warmup_fallbacks=sum(r["warmup_fallbacks"] for r in rows),
                            bins=aggregate.summary(),
                        )
                    )
                    (args.output / "summary.json").write_text(
                        json.dumps(summaries, indent=2, allow_nan=False)
                    )
    return 1 if any(s["invalid"] for s in summaries) else 0


if __name__ == "__main__":
    raise SystemExit(main())
