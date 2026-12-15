"""Shared helpers for checkpoint evaluation across paper_repro."""

from __future__ import annotations

import json
import os
import random
import re
import tempfile
import warnings
from collections.abc import Iterable
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torchrl.envs import Compose, TransformedEnv

from vizdoom.pettingzoo_wrapper.hide_and_seek_metrics import wilson_interval


_CHECKPOINT_STEP_RE = re.compile(r"checkpoint_(\d+)")


def checkpoint_step(path: str | Path) -> int:
    """Return numeric step from ``checkpoint_<step>`` in path, or -1 if absent."""
    match = _CHECKPOINT_STEP_RE.search(Path(path).as_posix())
    return int(match.group(1)) if match else -1


def resolve_checkpoint(path: str | Path) -> Path:
    """Accept a checkpoint or pick the highest numbered checkpoint in a run."""
    path = Path(path).expanduser().resolve()
    if path.is_file() and path.suffix == ".pt":
        return path
    if path.is_dir():
        checkpoints = []
        for candidate in (path / "checkpoints").glob("checkpoint_*.pt"):
            match = re.fullmatch(r"checkpoint_(\d+)\.pt", candidate.name)
            if match:
                checkpoints.append((int(match[1]), candidate))
        if checkpoints:
            return max(checkpoints)[1]
    raise ValueError(f"No checkpoint found at {path}")


def mean_or_none(values: Iterable[float | None]) -> float | None:
    present = [float(v) for v in values if v is not None]
    return float(np.mean(present)) if present else None


def fmt_num(value: Any, digits: int = 2) -> str:
    if value is None:
        return "-"
    if isinstance(value, float):
        return f"{value:.{digits}f}"
    return str(value)


def close_env(env):
    if env is not None and not getattr(env, "is_closed", False):
        env.close()


def close_reloaded_experiment(experiment):
    for name in ("rollout_env", "test_env", "logger"):
        resource = getattr(experiment, name, None)
        if resource is None:
            continue
        try:
            if name == "logger":
                resource.finish()
            else:
                close_env(resource)
        except Exception as exc:
            warnings.warn(f"Failed to close reloaded {name}: {exc}", stacklevel=2)


def make_env(experiment, seed, stack, label="Checkpoint"):
    """Build one unbatched CPU task env with the training transforms."""
    task = experiment.task
    env = task.get_env_fun(
        num_envs=1,
        continuous_actions=experiment.continuous_actions,
        seed=seed,
        device="cpu",
    )()
    stack.callback(close_env, env)
    env = TransformedEnv(env, Compose(*task.get_env_transforms(env))).to("cpu")
    stack.callback(close_env, env)
    if experiment.model_config.is_rnn:
        from benchmarl.experiment.experiment import _add_rnn_transforms

        base = env
        env = _add_rnn_transforms(
            lambda: base, experiment.group_map, experiment.model_config
        )()
        stack.callback(close_env, env)
    if env.batch_size:
        raise ValueError(f"{label} evaluation requires an unbatched task environment")
    return env


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def rate(successes, total):
    """JSON format with denominator and Wilson 95% interval."""
    low, high = wilson_interval(successes, total)
    return {
        "count": int(successes),
        "denominator": int(total),
        "rate": successes / total if total else None,
        "wilson95": [low, high],
    }


def atomic_write_text(path, text):
    """Replace ``path`` only once the whole text is on disk."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    handle, temporary = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        with os.fdopen(handle, "w") as out:
            out.write(text)
            out.flush()
            os.fsync(out.fileno())
        os.replace(temporary, path)
    except BaseException:
        Path(temporary).unlink(missing_ok=True)
        raise


def atomic_write_json(path, data):
    atomic_write_text(path, json.dumps(data, indent=2, allow_nan=False) + "\n")


def append_jsonl(path, row):
    """Append one complete JSON line and flush it (resumable)."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a") as out:
        out.write(json.dumps(row, allow_nan=False) + "\n")
        out.flush()
        os.fsync(out.fileno())


def read_jsonl(path):
    path = Path(path)
    if not path.exists():
        return []
    rows = []
    lines = path.read_text().splitlines()
    for number, line in enumerate(lines):
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            if number != len(lines) - 1:
                raise
    return rows
