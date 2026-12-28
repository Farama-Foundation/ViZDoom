#!/usr/bin/env python3

#####################################################################
# Multi-agent RL training example using BenchMARL's recommended Hydra
# workflow with ViZDoom's PettingZoo ParallelEnv wrapper.
#
# Requires:
#   pip install benchmarl hydra-core pettingzoo
#
# Algorithms, models, and experiment settings are composed by Hydra from
# `benchmarl_config.yaml` and BenchMARL's built-in `pkg://benchmarl.conf`
# tree (no manual imports of MappoConfig, VdnConfig, QmixConfig, etc.).
#
# Examples:
#   python examples/python/multi-agent/pettingzoo_learning_benchmarl.py
#   python examples/python/multi-agent/pettingzoo_learning_benchmarl.py algorithm=mappo
#   python examples/python/multi-agent/pettingzoo_learning_benchmarl.py algorithm=ippo task.config_file=/path/to/custom.cfg task.num_agents=4
#   python examples/python/multi-agent/pettingzoo_learning_benchmarl.py algorithm=vdn task.config_file=/path/to/cooperative.cfg task.num_agents=4
#   python examples/python/multi-agent/pettingzoo_learning_benchmarl.py -m algorithm=ippo,mappo seed=0,1
#
# Notes:
#   - Passing an explicit `task.config_file=...` uses engine rewards unless `task.frag_shaping=true` is also set (including an explicit `multi_duel.cfg`).
#   - Value-decomposition algorithms (`vdn`, `qmix`) average per-agent rewards into a shared team reward in BenchMARL, so pair them with cooperative scenarios.
#####################################################################

from __future__ import annotations

import itertools
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import gymnasium
import hydra
import numpy as np
import torch
from benchmarl.environments import Task, TaskClass
from benchmarl.experiment import Experiment
from benchmarl.hydra_config import (
    load_algorithm_config_from_hydra,
    load_experiment_config_from_hydra,
    load_model_config_from_hydra,
)
from hydra.core.config_store import ConfigStore
from hydra.core.hydra_config import HydraConfig
from omegaconf import DictConfig, OmegaConf
from pettingzoo.utils.wrappers import BaseParallelWrapper
from torchrl.data import Bounded, Composite
from torchrl.envs import EnvBase, RemoveEmptySpecs, Transform
from torchrl.envs.libs.pettingzoo import MarlGroupMapType, PettingZooWrapper
from torchrl.envs.transforms import ObservationTransform

import vizdoom as vzd
from vizdoom import pettingzoo_wrapper
from vizdoom.pettingzoo_wrapper.core.utils import discover_config


if __package__:
    from .pettingzoo_instance import FragReward
else:
    from pettingzoo_instance import FragReward


class _BenchmarlAdapterWrapper(BaseParallelWrapper):
    """Adapt core ViZDoom infos and episode ends for TorchRL / BenchMARL.

    - Keeps only flat scalar info entries (dropping nested ``reset_info`` dicts
      and ``notifications`` string lists) so TorchRL can tensorize ``infos``.
    - Marks joint truncation/recovery episode ends as terminated so TorchRL GAE
      never bootstraps from a black timeout frame or a fresh recovery frame.
    """

    @staticmethod
    def _filter(infos: dict[str, dict[str, Any]]) -> dict[str, dict[str, Any]]:
        filtered: dict[str, dict[str, Any]] = {}
        for agent, info in infos.items():
            if not isinstance(info, dict):
                filtered[agent] = {}
                continue
            filtered[agent] = {
                key: value
                for key, value in info.items()
                if isinstance(value, (bool, int, float, np.number))
            }
        return filtered

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        return obs, self._filter(infos)

    def step(self, actions):
        obs, rewards, terminations, truncations, infos = self.env.step(actions)
        if any(truncations.values()) or any(
            isinstance(info, dict) and info.get("recovery") for info in infos.values()
        ):
            terminations = dict.fromkeys(terminations, True)
            truncations = dict.fromkeys(truncations, False)
        return obs, rewards, terminations, truncations, self._filter(infos)


class _NormalizeImageTransform(ObservationTransform):
    """Scale uint8 RGB HWC observations from [0, 255] to float32 [0.0, 1.0]."""

    def __init__(self, in_keys: list[tuple[str, str]]) -> None:
        super().__init__(in_keys=in_keys, out_keys=in_keys)

    def _apply_transform(self, obs: torch.Tensor) -> torch.Tensor:
        return obs.to(torch.float32) / 255.0

    def _reset(self, tensordict, tensordict_reset):
        return self._call(tensordict_reset)

    def transform_observation_spec(self, observation_spec: Composite) -> Composite:
        for key in self.in_keys:
            if key in observation_spec.keys(True, True):
                spec = observation_spec[key]
                observation_spec[key] = Bounded(
                    low=0.0,
                    high=1.0,
                    shape=spec.shape,
                    dtype=torch.float32,
                    device=spec.device,
                )
        return observation_spec


@dataclass
class VizdoomTaskConfig:
    """Hydra structured config for ViZDoom PettingZoo tasks in BenchMARL."""

    config_file: str | None = None
    frag_shaping: bool = False
    num_agents: int = 2
    resolution: str = "160X120"
    skip_frames: int = 4
    frame_stack: int = 1
    timeout: int | None = None
    port: int = 5029
    netmode: int = 0
    render_mode: str | None = None


class VizdoomTaskClass(TaskClass):
    """BenchMARL ``TaskClass`` wrapping ``vizdoom.pettingzoo_wrapper``."""

    def __init__(self, name: str, config: dict[str, Any]) -> None:
        super().__init__(name, config)
        self._instance_counter = itertools.count()
        self._resolved_config = (
            Path(config["config_file"])
            if config.get("config_file") is not None
            else Path(vzd.scenarios_path) / "multi_duel.cfg"
        )
        self._probe = discover_config(str(self._resolved_config))

    def get_env_fun(
        self,
        num_envs: int,
        continuous_actions: bool,
        seed: int | None,
        device: Any,
    ) -> Callable[[], EnvBase]:
        cfg = self.config
        use_frag_shaping = cfg.get("config_file") is None or bool(
            cfg.get("frag_shaping", False)
        )

        def _make() -> EnvBase:
            slot = next(self._instance_counter)
            effective_seed = None if seed is None else int(seed) + slot * 1000
            wrappers: list[Callable[..., Any]] = []
            if use_frag_shaping:
                wrappers.append(FragReward)
            wrappers.append(_BenchmarlAdapterWrapper)

            raw_env = pettingzoo_wrapper.make(
                config_file=self._resolved_config,
                wrappers=wrappers,
                num_agents=int(cfg["num_agents"]),
                resolution=str(cfg["resolution"]),
                skip_frames=int(cfg["skip_frames"]),
                frame_stack=int(cfg["frame_stack"]),
                timeout=cfg.get("timeout"),
                port=int(cfg["port"]) + slot * 20,
                slot_index=slot,
                netmode=int(cfg["netmode"]),
                render_mode=cfg.get("render_mode"),
                continuous_actions=continuous_actions,
                seed=effective_seed,
            )
            try:
                obs_space = raw_env.observation_space(raw_env.possible_agents[0])
                if (
                    not isinstance(obs_space, gymnasium.spaces.Box)
                    or len(obs_space.shape) != 3
                ):
                    raise ValueError(
                        "This BenchMARL example expects a 3D RGB HWC Box observation space, "
                        f"got {obs_space!r}. Extend VizdoomTaskClass for Dict observations."
                    )

                # Omit TorchRL's outer `seed` so it does not override `effective_seed`
                # and trigger an extra worker restart on the initial reset.
                return PettingZooWrapper(
                    env=raw_env,
                    group_map=MarlGroupMapType.ALL_IN_ONE_GROUP,
                    categorical_actions=True,
                    device=device,
                    return_state=False,
                )
            except BaseException:
                raw_env.close()
                raise

        return _make

    def supports_continuous_actions(self) -> bool:
        return True

    def supports_discrete_actions(self) -> bool:
        return not any(
            vzd.is_delta_button(button) for button in self._probe.available_buttons
        )

    def has_render(self, env: EnvBase) -> bool:
        return self.config.get("render_mode") == "rgb_array"

    def max_steps(self, env: EnvBase) -> int:
        skip = max(1, int(self.config["skip_frames"]))
        timeout = self.config.get("timeout")
        episode_tics = (
            int(timeout) if timeout is not None else int(self._probe.episode_timeout)
        )
        if episode_tics <= 0:
            return 1000
        return max(1, (episode_tics + skip - 1) // skip)

    def group_map(self, env: EnvBase) -> dict[str, list[str]]:
        return env.group_map

    def get_env_transforms(self, env: EnvBase) -> list[Transform]:
        obs_keys = [(group, "observation") for group in self.group_map(env)]
        return [_NormalizeImageTransform(obs_keys), RemoveEmptySpecs()]

    def state_spec(self, env: EnvBase) -> Composite | None:
        return None

    def action_mask_spec(self, env: EnvBase) -> Composite | None:
        return None

    def observation_spec(self, env: EnvBase) -> Composite:
        observation_spec = env.observation_spec.clone()
        for group in self.group_map(env):
            group_obs_spec = observation_spec[group]
            for key in list(group_obs_spec.keys()):
                if key != "observation":
                    del group_obs_spec[key]
        return observation_spec

    def info_spec(self, env: EnvBase) -> Composite | None:
        observation_spec = env.observation_spec.clone()
        for group in self.group_map(env):
            group_obs_spec = observation_spec[group]
            for key in list(group_obs_spec.keys()):
                if key != "info":
                    del group_obs_spec[key]
            if group_obs_spec.is_empty():
                del observation_spec[group]
        if observation_spec.is_empty():
            return None
        return observation_spec

    def action_spec(self, env: EnvBase) -> Composite:
        return env.full_action_spec

    @staticmethod
    def env_name() -> str:
        return "vizdoom"


class VizdoomTask(Task):
    """BenchMARL task enum for ViZDoom PettingZoo environments."""

    PETTINGZOO = None

    @staticmethod
    def associated_class():
        return VizdoomTaskClass


def _register_hydra_configs() -> None:
    """Register the structured ViZDoom task schema for Hydra validation."""
    cs = ConfigStore.instance()
    cs.store(group="task/vizdoom", name="pettingzoo", node=VizdoomTaskConfig)


_register_hydra_configs()


def build_experiment(cfg: DictConfig) -> Experiment:
    """Build a BenchMARL ``Experiment`` from a composed Hydra ``DictConfig``."""
    exp_cfg = load_experiment_config_from_hydra(cfg.experiment)
    if exp_cfg.parallel_collection:
        raise ValueError(
            "This example only supports serial collection "
            "(experiment.parallel_collection=false); BenchMARL replicates a single "
            "TaskClass.get_env_fun across ParallelEnv workers, which would duplicate "
            "per-worker seeds."
        )
    task_cfg_obj = OmegaConf.to_object(cfg.task)
    task_config = (
        dict(task_cfg_obj.__dict__)
        if hasattr(task_cfg_obj, "__dict__")
        else dict(task_cfg_obj)  # type: ignore[arg-type]
    )
    return Experiment(
        task=VizdoomTask.PETTINGZOO.get_task(task_config),
        algorithm_config=load_algorithm_config_from_hydra(cfg.algorithm),
        model_config=load_model_config_from_hydra(cfg.model),
        critic_model_config=load_model_config_from_hydra(cfg.critic_model),
        seed=int(cfg.seed),
        config=exp_cfg,
    )


@hydra.main(
    version_base=None,
    config_path=".",
    config_name="benchmarl_config",
)
def hydra_experiment(cfg: DictConfig) -> None:
    """Run a BenchMARL experiment on ViZDoom configured via Hydra."""
    hydra_choices = HydraConfig.get().runtime.choices
    print(f"\nAlgorithm: {hydra_choices.algorithm}, Task: {hydra_choices.task}")
    print("\nLoaded config:\n")
    print(OmegaConf.to_yaml(cfg))

    experiment = build_experiment(cfg)
    experiment.run()


if __name__ == "__main__":
    hydra_experiment()  # type: ignore[call-arg]
