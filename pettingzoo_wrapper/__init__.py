"""Scenario-independent ViZDoom PettingZoo environments."""

from collections.abc import Callable, Sequence
from pathlib import Path

from pettingzoo import ParallelEnv

from vizdoom.pettingzoo_wrapper.core import VizdoomParallelEnv
from vizdoom.pettingzoo_wrapper.core.base_env import apply_wrapper


__all__ = ["VizdoomParallelEnv", "make"]


def make(
    config_file: str | Path,
    *,
    wrappers: Sequence[Callable[[ParallelEnv], ParallelEnv]] = (),
    **kwargs,
) -> ParallelEnv:
    """Load a multiplayer config path and apply wrappers in the given order."""
    env = VizdoomParallelEnv(config_file=config_file, **kwargs)
    try:
        for wrapper in wrappers:
            env = apply_wrapper(env, wrapper)
        return env
    except BaseException:
        env.close()
        raise
