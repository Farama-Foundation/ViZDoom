"""Generic game-variable vector observations for ViZDoom PettingZoo environments.

By default agents observe raw pixels (and optionally stereo audio). This module
lets any scenario expose numeric game/info variables directly alongside visual
observations as a normalized ``float32`` ``"vector"`` entry.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from types import MappingProxyType
from typing import Any

import numpy as np
from gymnasium import spaces
from pettingzoo.utils.wrappers import BaseParallelWrapper


@dataclass(frozen=True)
class VectorObsSpec:
    """Specification for building per-agent vector observations from ``infos``.

    Attributes:
        keys: Game/info variable names to expose, in order, for each counted agent.
        scale: Per-key normalization divisor (``value / scale``). Omitted keys default to ``1.0``.
        include_self: Include the acting agent's own values first.
        include_others: Include all other agents' values ordered by ``possible_agents``.
    """

    keys: Sequence[str]
    scale: Mapping[str, float] = field(default_factory=dict)
    include_self: bool = True
    include_others: bool = True

    def __post_init__(self) -> None:
        keys = tuple(self.keys)
        if not keys or any(not isinstance(k, str) or not k for k in keys):
            raise ValueError(
                "VectorObsSpec.keys must contain at least one non-empty key"
            )
        if not self.include_self and not self.include_others:
            raise ValueError("VectorObsSpec must include self, others, or both")
        normalized_scale: dict[str, float] = {}
        for key, divisor in dict(self.scale).items():
            value = float(divisor)
            if not math.isfinite(value) or value == 0.0:
                raise ValueError(
                    f"VectorObsSpec.scale[{key!r}] must be finite and non-zero, got {divisor!r}"
                )
            normalized_scale[key] = value
        object.__setattr__(self, "keys", keys)
        object.__setattr__(self, "scale", MappingProxyType(normalized_scale))

    def vector_size(self, num_agents: int) -> int:
        agents_counted = (1 if self.include_self else 0) + (
            (num_agents - 1) if self.include_others else 0
        )
        return len(self.keys) * agents_counted

    def agent_order(self, agent: str, possible_agents: Sequence[str]) -> list[str]:
        order: list[str] = []
        if self.include_self:
            order.append(agent)
        if self.include_others:
            order.extend(a for a in possible_agents if a != agent)
        return order


# Default per-scenario vector observation specs (opt-in via vector_obs=True).
SCENARIO_VECTOR_OBS: Mapping[str, VectorObsSpec] = MappingProxyType(
    {
        "health_gathering_multi_agent": VectorObsSpec(
            keys=("HEALTH",),
            scale={"HEALTH": 100.0},
        ),
    }
)


class VectorStateObservationWrapper(BaseParallelWrapper):
    """Augment each agent's observation with a ``"vector"`` key built from ``infos``.

    Plain image observations become ``{"observation": <image>, "vector": <float32>}``.
    Existing ``Dict`` observations keep their keys and gain ``"vector"``.
    Note: this augments per-agent local observations; ``state()``/``state_space``
    continues to delegate to the wrapped environment.
    """

    def __init__(self, env, spec: VectorObsSpec) -> None:
        super().__init__(env)
        self.spec = spec
        self._vector_size = spec.vector_size(len(self.possible_agents))
        self._observation_spaces: dict[str, spaces.Space] = {}
        for agent in self.possible_agents:
            base = self.env.observation_space(agent)
            if isinstance(base, spaces.Dict):
                if "vector" in base.spaces:
                    raise ValueError(
                        "Cannot add 'vector' observation key: wrapped env already exposes 'vector'"
                    )
                fields = dict(base.spaces)
            else:
                fields = {"observation": base}
            fields["vector"] = spaces.Box(
                low=-np.inf,
                high=np.inf,
                shape=(self._vector_size,),
                dtype=np.float32,
            )
            self._observation_spaces[agent] = spaces.Dict(fields)

    def observation_space(self, agent: str) -> spaces.Space:
        return self._observation_spaces[agent]

    def _build_vector(self, agent: str, infos: dict[str, dict[str, Any]]) -> np.ndarray:
        spec = self.spec
        values: list[float] = []
        for other in spec.agent_order(agent, self.possible_agents):
            other_info = infos.get(other) or {}
            reset_info = other_info.get("reset_info")
            source = reset_info if isinstance(reset_info, dict) else other_info
            for key in spec.keys:
                raw = source.get(key, 0.0)
                values.append(float(raw) / spec.scale.get(key, 1.0))
        return np.asarray(values, dtype=np.float32)

    def _augment(
        self,
        obs: dict[str, Any],
        infos: dict[str, dict[str, Any]],
    ) -> dict[str, dict[str, np.ndarray]]:
        augmented = {}
        for agent, value in obs.items():
            fields = dict(value) if isinstance(value, dict) else {"observation": value}
            fields["vector"] = self._build_vector(agent, infos)
            augmented[agent] = fields
        return augmented

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        return self._augment(obs, infos), infos

    def step(self, actions):
        obs, rewards, terminations, truncations, infos = self.env.step(actions)
        if not obs:
            return obs, rewards, terminations, truncations, infos
        return self._augment(obs, infos), rewards, terminations, truncations, infos
