"""Immutable recipe table for shipped ViZDoom multi-agent scenarios."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType
from typing import Any

from pettingzoo import ParallelEnv

import vizdoom as vzd
from vizdoom.pettingzoo_wrapper.modalities.communication import CommunicationWrapper
from vizdoom.pettingzoo_wrapper.modalities.vector import (
    SCENARIO_VECTOR_OBS,
    VectorObsSpec,
)
from vizdoom.pettingzoo_wrapper.wrappers.rewards import (
    CommunicationRewardWrapper,
    DeathmatchRewardWrapper,
    HealthGatheringRewardWrapper,
    HideAndSeekRewardWrapper,
    PitfallRewardWrapper,
    RemedyRushRewardWrapper,
    SimpleTagRewardWrapper,
)


COMMUNICATION_SCENARIOS = ("simple_communication", "simple_no_communication")
NO_CHAT_SCENARIOS = ("simple_no_communication",)


@dataclass(frozen=True)
class ScenarioSpec:
    """Built-in configuration and wrapper recipe for a shipped multi-agent scenario."""

    config_file: str
    wrapper_builder: Callable[..., ParallelEnv] | None = None
    player_colorsets: tuple[int, ...] | None = None
    vector_obs: VectorObsSpec | None = None
    required_num_agents: int | None = None
    require_sync: bool = False

    def resolve_config_path(self) -> Path:
        return Path(vzd.scenarios_path) / self.config_file


def _build_communication_stack(
    env: ParallelEnv,
    *,
    force_no_chat: bool = False,
    communication: bool = True,
    chat_tokens=None,
    chat_cooldown_tics: int = 35,
    reward_kwargs: dict[str, Any] | None = None,
) -> ParallelEnv:
    env = CommunicationWrapper(
        env,
        communication=False if force_no_chat else bool(communication),
        chat_tokens=chat_tokens,
        chat_cooldown_tics=chat_cooldown_tics,
    )
    return CommunicationRewardWrapper(env, **(reward_kwargs or {}))


def _build_no_chat_stack(
    env: ParallelEnv,
    *,
    communication: bool = False,
    chat_tokens=None,
    chat_cooldown_tics: int = 35,
    reward_kwargs: dict[str, Any] | None = None,
) -> ParallelEnv:
    return _build_communication_stack(
        env,
        force_no_chat=True,
        communication=False,
        chat_tokens=chat_tokens,
        chat_cooldown_tics=chat_cooldown_tics,
        reward_kwargs=reward_kwargs,
    )


SCENARIOS: Mapping[str, ScenarioSpec] = MappingProxyType(
    {
        "multi_duel": ScenarioSpec(
            config_file="multi_duel.cfg",
            wrapper_builder=DeathmatchRewardWrapper,
        ),
        "multi_duel_pistol": ScenarioSpec(
            config_file="multi_duel_pistol.cfg",
            wrapper_builder=DeathmatchRewardWrapper,
        ),
        "multi_duel_pistol_big": ScenarioSpec(
            config_file="multi_duel_pistol_big.cfg",
            wrapper_builder=DeathmatchRewardWrapper,
        ),
        "multi_duel_hide_and_seek": ScenarioSpec(
            config_file="multi_duel_hide_and_seek.cfg",
            wrapper_builder=HideAndSeekRewardWrapper,
            required_num_agents=2,
        ),
        "simple_tag": ScenarioSpec(
            config_file="simple_tag.cfg",
            wrapper_builder=SimpleTagRewardWrapper,
            player_colorsets=(3, 3, 3, 0),
            required_num_agents=4,
        ),
        "simple_tag_audio": ScenarioSpec(
            config_file="simple_tag_audio.cfg",
            wrapper_builder=SimpleTagRewardWrapper,
            player_colorsets=(3, 3, 3, 0),
            required_num_agents=4,
        ),
        "health_gathering_multi_agent": ScenarioSpec(
            config_file="health_gathering_multi_agent.cfg",
            wrapper_builder=HealthGatheringRewardWrapper,
            vector_obs=SCENARIO_VECTOR_OBS["health_gathering_multi_agent"],
        ),
        "remedy_rush_multi_agent": ScenarioSpec(
            config_file="remedy_rush_multi_agent.cfg",
            wrapper_builder=RemedyRushRewardWrapper,
        ),
        "pitfall_multi_agent": ScenarioSpec(
            config_file="pitfall_multi_agent.cfg",
            wrapper_builder=PitfallRewardWrapper,
        ),
        "simple_communication": ScenarioSpec(
            config_file="simple_communication.cfg",
            wrapper_builder=_build_communication_stack,
            required_num_agents=2,
            require_sync=True,
        ),
        "simple_no_communication": ScenarioSpec(
            config_file="simple_no_communication.cfg",
            wrapper_builder=_build_no_chat_stack,
            required_num_agents=2,
            require_sync=True,
        ),
    }
)


def list_scenarios() -> tuple[str, ...]:
    """Return sorted names of all built-in multi-agent scenarios."""
    return tuple(sorted(SCENARIOS))
