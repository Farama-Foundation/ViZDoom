"""Generic composable PettingZoo parallel wrappers for any ViZDoom scenario."""

from __future__ import annotations

from typing import Any

from pettingzoo import ParallelEnv
from pettingzoo.utils.wrappers import BaseParallelWrapper


INTERNAL_INFO_KEYS = ("_hidden_reset", "reset_info", "notifications")


def _strip_internal_infos(infos: dict[str, Any]) -> dict[str, Any]:
    for info in infos.values():
        if isinstance(info, dict):
            info.setdefault("recovery", False)
            for key in INTERNAL_INFO_KEYS:
                info.pop(key, None)
    return infos


class InternalInfoFilter(BaseParallelWrapper):
    """Strip internal wrapper-plumbing keys (``INTERNAL_INFO_KEYS``) from ``infos``."""

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        return obs, _strip_internal_infos(infos)

    def step(self, actions):
        obs, rewards, terminations, truncations, infos = self.env.step(actions)
        return obs, rewards, terminations, truncations, _strip_internal_infos(infos)


class SharedRewardWrapper(BaseParallelWrapper):
    """Pool per-agent rewards into a shared team reward (``sum`` or ``mean``).

    Preserves each agent's original unpooled reward under ``infos[agent]["individual_reward"]``.
    Note: ``agg="sum"`` duplicates rewards on scenarios that already emit shared team payoffs
    (e.g. communication) and cancels zero-sum rewards; use ``agg="mean"`` or inspect
    ``individual_reward`` when needed.
    """

    def __init__(self, env: ParallelEnv, *, agg: str = "mean") -> None:
        if agg not in ("sum", "mean"):
            raise ValueError(f"agg must be 'sum' or 'mean', got {agg!r}")
        super().__init__(env)
        self.agg = agg

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        for agent, info in infos.items():
            if isinstance(info, dict):
                info["individual_reward"] = 0.0
        return obs, infos

    def step(self, actions: dict[str, Any]):
        obs, rewards, terminations, truncations, infos = self.env.step(actions)

        values = list(rewards.values())
        pooled = 0.0
        if values:
            pooled = sum(values) / len(values) if self.agg == "mean" else sum(values)

        shared_rewards = {}
        for agent, reward in rewards.items():
            if isinstance(infos.get(agent), dict):
                infos[agent]["individual_reward"] = float(reward)
            shared_rewards[agent] = pooled

        return obs, shared_rewards, terminations, truncations, infos
