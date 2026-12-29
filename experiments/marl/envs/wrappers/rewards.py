"""Built-in scenario reward wrappers for shipped ViZDoom multi-agent scenarios."""

from __future__ import annotations

from typing import Any

import numpy as np
from pettingzoo import ParallelEnv
from pettingzoo.utils.wrappers import BaseParallelWrapper

from experiments.marl.envs.wrappers.common import SharedRewardWrapper
from experiments.marl.hide_and_seek_metrics import INVALID_OUTCOME


__all__ = [
    "CommunicationRewardWrapper",
    "DeathmatchRewardWrapper",
    "HealthGatheringRewardWrapper",
    "HideAndSeekRewardWrapper",
    "PitfallRewardWrapper",
    "RemedyRushRewardWrapper",
    "SharedRewardWrapper",
    "SimpleTagRewardWrapper",
]


def _reset_info(info: dict[str, Any]) -> dict[str, Any] | None:
    reset_info = info.get("reset_info")
    if isinstance(reset_info, dict):
        return reset_info
    return None


class CommunicationRewardWrapper(BaseParallelWrapper):
    """Shared team rewards for ``simple_communication`` and ``simple_no_communication``.

    ``USER40`` starts at 1 and ends at ``n + 1`` for ``n`` completed stages.
    ``USER41`` signals solved and ``USER42`` counts wrong presses.
    ``communication_outcome_code`` is:
      - 0 while running (and at reset)
      - 1 for success
      - 2 for timeout
      - 3 for recovery / counter rollback / death / unexpected end
      - 4 for a wrong choice
    """

    def __init__(
        self,
        env: ParallelEnv,
        *,
        stage_reward: float = 1.0,
        success_reward: float = 1.0,
        wrong_press_penalty: float = 10.0,
        timeout_penalty: float = 20.0,
        step_cost: float = 0.01,
        clue_reward: float = 0.0,
    ) -> None:
        super().__init__(env)
        if len(env.possible_agents) != 2 or len(set(env.possible_agents)) != 2:
            raise ValueError("Communication requires exactly two agents")
        for name, value in (
            ("stage_reward", stage_reward),
            ("success_reward", success_reward),
            ("wrong_press_penalty", wrong_press_penalty),
            ("timeout_penalty", timeout_penalty),
            ("step_cost", step_cost),
            ("clue_reward", clue_reward),
        ):
            try:
                value = float(value)
            except (TypeError, ValueError, OverflowError) as exc:
                raise ValueError(f"{name} must be finite and nonnegative") from exc
            if not np.isfinite(value) or value < 0:
                raise ValueError(f"{name} must be finite and nonnegative")
            setattr(self, name, value)
        self._counter_keys = ("USER40", "USER41", "USER42")
        self._high_water: dict[str, float] = {}
        self._round_done = False

    @property
    def agents(self):
        return [] if self._round_done else self.env.agents

    @agents.setter
    def agents(self, value) -> None:
        self._round_done = not value

    def _team_counters(self, infos: dict[str, Any]) -> dict[str, float]:
        counters = dict.fromkeys(self._counter_keys, 0.0)
        for agent in self.possible_agents:
            info = infos.get(agent)
            if not isinstance(info, dict):
                raise ValueError(f"Communication requires counter infos for {agent}")
            for key in self._counter_keys:
                try:
                    value = float(info[key])
                except (KeyError, TypeError, ValueError, OverflowError) as exc:
                    raise ValueError(
                        f"Communication requires finite nonnegative {key} for {agent}"
                    ) from exc
                if not np.isfinite(value) or value < 0:
                    raise ValueError(
                        f"Communication requires finite nonnegative {key} for {agent}"
                    )
                counters[key] = max(counters[key], value)
        return counters

    def _annotate(self, infos: dict[str, Any], outcome: int = 0) -> None:
        for agent in self.possible_agents:
            infos[agent].update(
                communication_success=float(self._high_water["USER41"] > 0),
                communication_stages_completed=max(
                    0.0, self._high_water["USER40"] - 1.0
                ),
                communication_wrong_presses=self._high_water["USER42"],
                communication_outcome_code=float(outcome),
                communication_first_choice_made=float(self._first_choice_made),
                communication_first_choice_correct=float(self._first_choice_correct),
                communication_first_choice_ambiguous=float(
                    self._first_choice_ambiguous
                ),
            )

    def reset(self, seed=None, options=None):
        self._high_water = {}
        self._round_done = False
        obs, infos = self.env.reset(seed=seed, options=options)
        self._high_water = self._team_counters(infos)
        self._first_choice_made = (
            self._high_water["USER40"] > 1 or self._high_water["USER42"] > 0
        )
        self._first_choice_correct = -1
        self._first_choice_ambiguous = self._first_choice_made
        self._clue_rewarded = any(
            info.get("communication_clue_seen", 0) > 0 for info in infos.values()
        )
        self._annotate(infos)
        return obs, infos

    def step(self, actions: dict[str, Any]):
        if not self.agents:
            return {}, {}, {}, {}, {}
        if not self._high_water:
            raise RuntimeError("Communication requires reset before step")
        obs, _, terminations, truncations, infos = self.env.step(actions)
        if not infos:
            self._round_done = True
            return {}, {}, {}, {}, {}
        counters = self._team_counters(infos)
        recovered = any(
            info.get("recovery") or _reset_info(info) is not None
            for info in infos.values()
        )
        dead = any(
            info.get("player_dead") or info.get("just_died") for info in infos.values()
        )
        dropped = any(
            counters[key] < self._high_water[key] for key in self._counter_keys
        )
        success = counters["USER41"] > 0
        wrong = counters["USER42"] > self._high_water["USER42"]
        timed_out = any(truncations.values())
        unexpected_end = any(terminations.values()) or (
            not timed_out and set(self.env.agents) != set(self.possible_agents)
        )
        outcome = 0
        if recovered or dead or dropped:
            outcome = 3
        elif success:
            outcome = 1
        elif wrong:
            outcome = 4
        elif timed_out:
            outcome = 2
        elif unexpected_end:
            outcome = 3

        team_reward = -self.step_cost
        if outcome != 3:
            if not self._clue_rewarded and any(
                info.get("communication_clue_seen", 0) > 0 for info in infos.values()
            ):
                team_reward += self.clue_reward
                self._clue_rewarded = True
            if not self._first_choice_made:
                advanced = counters["USER40"] > self._high_water["USER40"]
                if advanced or wrong:
                    self._first_choice_made = True
                    self._first_choice_ambiguous = advanced and wrong
                    self._first_choice_correct = (
                        -1 if self._first_choice_ambiguous else int(advanced)
                    )
            team_reward += self.stage_reward * max(
                0.0, counters["USER40"] - self._high_water["USER40"]
            )
            team_reward -= self.wrong_press_penalty * max(
                0.0, counters["USER42"] - self._high_water["USER42"]
            )
            if success and self._high_water["USER41"] <= 0:
                team_reward += self.success_reward
            if outcome == 2:
                team_reward -= self.timeout_penalty
            self._high_water = {
                key: max(self._high_water[key], counters[key])
                for key in self._counter_keys
            }
        self._annotate(infos, outcome)
        rewards = dict.fromkeys(self.possible_agents, team_reward)
        terminations = dict.fromkeys(self.possible_agents, outcome in (1, 4))
        truncations = dict.fromkeys(self.possible_agents, outcome in (2, 3))
        if outcome:
            self._round_done = True
        return obs, rewards, terminations, truncations, infos


class SimpleTagRewardWrapper(BaseParallelWrapper):
    """Zero-sum team rewards for 4-player ``simple_tag`` and ``simple_tag_audio``."""

    def __init__(self, env: ParallelEnv) -> None:
        super().__init__(env)
        if env.possible_agents != [f"agent_{i}" for i in range(4)]:
            raise ValueError(
                "Simple Tag requires exactly four agents (three hunters, one prey)"
            )
        self._round_done = False

    @property
    def agents(self):
        return [] if self._round_done else self.env.agents

    @agents.setter
    def agents(self, value) -> None:
        self._round_done = not value

    def _annotate(self, infos: dict[str, Any], outcome: int = 0) -> None:
        for index, agent in enumerate(self.possible_agents):
            info = infos[agent]
            if not all(key in info for key in ("USER50", "USER51", "USER52")):
                raise ValueError("Simple Tag config requires USER50, USER51 and USER52")
            info["tag_role_code"] = float(index == 3)
            info["tag_outcome_code"] = float(outcome)
            info["tag_round_seconds"] = float(info["USER52"]) / 35.0

    def reset(self, seed=None, options=None):
        self._round_done = False
        for attempt in range(4):
            obs, infos = self.env.reset(
                seed=seed if attempt == 0 else None, options=options
            )
            self._annotate(infos)
            if not any(
                info.get("player_dead") or info["USER50"] for info in infos.values()
            ):
                return obs, infos
        raise RuntimeError(
            "Simple Tag could not obtain a live, uncaught four-player reset"
        )

    def step(self, actions: dict[str, Any]):
        if not self.agents:
            return {}, {}, {}, {}, {}
        obs, _, terminations, truncations, infos = self.env.step(actions)
        if not infos:
            self._round_done = True
            return {}, {}, {}, {}, {}
        self._annotate(infos)
        recovered = any(info.get("recovery") for info in infos.values())
        caught = any(float(info["USER50"]) > 0 for info in infos.values())
        timed_out = bool(truncations) and all(truncations.values())
        unexpected_end = any(terminations.values()) or any(
            info.get("player_dead") for info in infos.values()
        )
        outcome = 0
        if recovered:
            outcome = 3
        elif caught:
            outcome = 1
        elif timed_out:
            outcome = 2
        elif unexpected_end:
            outcome = 3
        team_reward = 10.0 if outcome == 1 else -10.0 if outcome == 2 else 0.0
        rewards = {
            agent: team_reward if index < 3 else -team_reward
            for index, agent in enumerate(self.possible_agents)
        }
        self._annotate(infos, outcome)
        if outcome:
            terminations = dict.fromkeys(self.possible_agents, outcome == 1)
            truncations = dict.fromkeys(self.possible_agents, outcome != 1)
            self._round_done = True
        return obs, rewards, terminations, truncations, infos


_DEATHMATCH_DELTA_REWARDS = {
    "FRAGCOUNT": 1.0,
    "DEATHCOUNT": -1.0,
    "DAMAGECOUNT": 0.0025,
    "DAMAGE_TAKEN": -0.0025,
}
_DEATHMATCH_SIGNED_COUNTERS = frozenset({"FRAGCOUNT"})
_DEATHMATCH_AMMO_COST = 0.005
_DEATHMATCH_AMMO_VARIABLE = "SELECTED_WEAPON_AMMO"


class DeathmatchRewardWrapper(BaseParallelWrapper):
    """Delta-based frag/death/damage/ammo reward shaping for deathmatch scenarios."""

    def __init__(
        self,
        env: ParallelEnv,
        *,
        delta_rewards: dict[str, float] | None = None,
        ammo_cost: float = _DEATHMATCH_AMMO_COST,
    ) -> None:
        super().__init__(env)
        self.delta_rewards = dict(
            _DEATHMATCH_DELTA_REWARDS if delta_rewards is None else delta_rewards
        )
        self.ammo_cost = float(ammo_cost)
        self.prev_vars: dict[str, dict[str, float]] = {}
        self._counters_checked = False

    @property
    def _tracked_variables(self) -> tuple[str, ...]:
        names = list(self.delta_rewards)
        if self.ammo_cost:
            names.append(_DEATHMATCH_AMMO_VARIABLE)
        return tuple(names)

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        self.check_ctr(infos)
        self.prev_vars = {
            agent: {
                name: infos[agent][name]
                for name in self._tracked_variables
                if isinstance(infos.get(agent), dict) and name in infos[agent]
            }
            for agent in infos
        }
        return obs, infos

    def check_ctr(self, infos: dict[str, Any]) -> None:
        if self._counters_checked:
            return
        for agent, info in infos.items():
            if not isinstance(info, dict):
                return
            present = [n for n in self.delta_rewards if n in info]
            missing = [n for n in self.delta_rewards if n not in info]
            if not present:
                return
            if missing:
                raise ValueError(
                    f"DeathmatchRewardWrapper needs {sorted(missing)} in the "
                    f"scenario's available_game_variables (agent {agent!r} "
                    f"reported {sorted(info)})"
                )
        self._counters_checked = True

    def step(self, actions: dict[str, Any]):
        obs, rewards, terminations, truncations, infos = self.env.step(actions)
        if not infos:
            return obs, rewards, terminations, truncations, infos

        for agent, info in infos.items():
            if _reset_info(info) is not None or info.get("recovery"):
                self.prev_vars[agent] = {}

            shaping_reward = 0.0
            previous = self.prev_vars.get(agent, {})
            for name, weight in self.delta_rewards.items():
                if name not in previous or name not in info:
                    continue
                delta = info[name] - previous[name]
                if delta > 1e-8 or (
                    delta < -1e-8 and name in _DEATHMATCH_SIGNED_COUNTERS
                ):
                    shaping_reward += delta * weight
            ammo_known = (
                _DEATHMATCH_AMMO_VARIABLE in info
                and info[_DEATHMATCH_AMMO_VARIABLE] >= 0
            )
            if self.ammo_cost and ammo_known and _DEATHMATCH_AMMO_VARIABLE in previous:
                spent = (
                    previous[_DEATHMATCH_AMMO_VARIABLE]
                    - info[_DEATHMATCH_AMMO_VARIABLE]
                )
                if spent > 1e-8:
                    shaping_reward -= spent * self.ammo_cost

            rewards[agent] = float(rewards.get(agent, 0.0)) + shaping_reward
            self.prev_vars[agent] = {
                name: (
                    info[name]
                    if name in info
                    and (name != _DEATHMATCH_AMMO_VARIABLE or ammo_known)
                    else previous.get(name, info.get(name))
                )
                for name in self._tracked_variables
                if name in info or name in previous
            }

        return obs, rewards, terminations, truncations, infos


_HIDE_AND_SEEK_DAMAGE_SHAPING = 0.0025
_HIDE_AND_SEEK_YAW_SHAPING = 0
_HS_ROUND_OVER = "USER53"
_HS_SHOOTER_ALIVE = "USER54"
_HS_HIDER_ALIVE = "USER55"
_HS_ROCKETS_FIRED = "USER56"
_HS_SHOOTER_YAW_ERROR_MDEG = "USER59"


class HideAndSeekRewardWrapper(BaseParallelWrapper):
    """Zero-sum asymmetric shooter vs. hider reward wrapper for ``multi_duel_hide_and_seek``."""

    roles = {"agent_0": "shooter", "agent_1": "hider"}
    role_codes = {"agent_0": 0.0, "agent_1": 1.0}
    outcome_codes = {
        "ongoing": 0.0,
        "shooter_win": 1.0,
        "hider_win": 2.0,
        "hider_escape": 3.0,
        "draw": 4.0,
        "hider_suicide": 5.0,
        "invalid": float(INVALID_OUTCOME),
    }
    max_spawn_retries = 3

    def __init__(
        self,
        env: ParallelEnv,
        *,
        win_reward: float = 1.0,
        damage_shaping: float = _HIDE_AND_SEEK_DAMAGE_SHAPING,
        yaw_shaping: float = _HIDE_AND_SEEK_YAW_SHAPING,
        gamma: float = 0.99,
    ) -> None:
        super().__init__(env)
        self.win_reward = float(win_reward)
        self.damage_shaping = float(damage_shaping)
        self.yaw_shaping = float(yaw_shaping)
        self.gamma = float(gamma)
        self._previous_deaths: dict[str, float] = {}
        self._previous_shooter_ammo: float | None = None
        self._previous_damage: float | None = None
        self._previous_yaw_potential: float | None = None
        self._rocket_shots = 0.0
        self._spawn_retries = 0
        self._round_done = False

    @property
    def agents(self):
        return [] if self._round_done else self.env.agents

    @agents.setter
    def agents(self, value) -> None:
        self._round_done = not value

    def _validate_and_annotate(self, infos: dict[str, Any]) -> None:
        if set(infos) != set(self.roles):
            raise ValueError(
                "HideAndSeekRewardWrapper requires exactly agent_0 (shooter) "
                "and agent_1 (hider)"
            )
        for agent in self.roles:
            if "DEATHCOUNT" not in infos.get(agent, {}):
                raise ValueError(
                    "HideAndSeekRewardWrapper requires DEATHCOUNT in the "
                    f"scenario's available_game_variables ({agent!r})"
                )
            infos[agent]["hide_and_seek_role_code"] = self.role_codes[agent]
            infos[agent]["hide_and_seek_outcome_code"] = self.outcome_codes["ongoing"]
            infos[agent]["hide_and_seek_rocket_shots"] = self._rocket_shots
            infos[agent]["hide_and_seek_spawn_retries"] = float(self._spawn_retries)

    @staticmethod
    def _dead_at_reset(infos: dict[str, Any]) -> bool:
        for info in infos.values():
            if not isinstance(info, dict):
                continue
            if info.get("player_dead") or float(info.get("DEAD", 0.0) or 0.0) > 0:
                return True
        return False

    @staticmethod
    def _yaw_potential(info: dict[str, Any]) -> float | None:
        yaw = info.get(_HS_SHOOTER_YAW_ERROR_MDEG)
        if yaw is None:
            return None
        if _HS_SHOOTER_ALIVE in info and _HS_HIDER_ALIVE in info:
            if not (
                float(info[_HS_SHOOTER_ALIVE]) > 0 and float(info[_HS_HIDER_ALIVE]) > 0
            ):
                return None
        return -min(max(float(yaw) / 1000.0, 0.0), 180.0) / 180.0

    def _start_round(self, infos: dict[str, Any]) -> None:
        self._previous_deaths = {
            agent: float(infos[agent]["DEATHCOUNT"]) for agent in self.roles
        }
        shooter_ammo = infos["agent_0"].get("SELECTED_WEAPON_AMMO")
        self._previous_shooter_ammo = (
            None if shooter_ammo is None else float(shooter_ammo)
        )
        self._previous_damage = float(infos["agent_0"].get("DAMAGECOUNT", 0.0))
        self._previous_yaw_potential = self._yaw_potential(infos["agent_0"])
        self._rocket_shots = 0.0
        for info in infos.values():
            info["hide_and_seek_rocket_shots"] = self._rocket_shots
            info["hide_and_seek_spawn_retries"] = float(self._spawn_retries)

    def reset(self, seed=None, options=None):
        self._round_done = False
        obs, infos = self.env.reset(seed=seed, options=options)
        self._validate_and_annotate(infos)
        self._spawn_retries = 0
        while (
            self._dead_at_reset(infos) and self._spawn_retries < self.max_spawn_retries
        ):
            self._spawn_retries += 1
            obs, infos = self.env.reset(seed=None, options=options)
            self._validate_and_annotate(infos)
        self._start_round(infos)
        return obs, infos

    def _update_rocket_shots(self, infos: dict[str, Any]) -> None:
        fired = infos["agent_0"].get(_HS_ROCKETS_FIRED)
        if fired is not None:
            self._rocket_shots = float(fired)
            return
        shooter_ammo = infos["agent_0"].get("SELECTED_WEAPON_AMMO")
        if shooter_ammo is not None:
            shooter_ammo = float(shooter_ammo)
            if self._previous_shooter_ammo is not None:
                self._rocket_shots += max(
                    0.0, self._previous_shooter_ammo - shooter_ammo
                )
            self._previous_shooter_ammo = shooter_ammo

    def _shooter_damage_delta(self, infos: dict[str, Any]) -> float:
        dealt = infos["agent_0"].get("DAMAGECOUNT")
        if dealt is None:
            return 0.0
        dealt = float(dealt)
        previous = dealt if self._previous_damage is None else self._previous_damage
        self._previous_damage = dealt
        delta = dealt - previous
        return delta if delta > 1e-8 else 0.0

    def _damage_shaping(self, dealt: float) -> dict[str, float]:
        if not self.damage_shaping or dealt <= 0.0:
            return {"agent_0": 0.0, "agent_1": 0.0}
        return {
            "agent_0": dealt * self.damage_shaping,
            "agent_1": -dealt * self.damage_shaping,
        }

    def _yaw_shaping(self, infos: dict[str, Any], terminal: bool) -> float:
        if not self.yaw_shaping:
            return 0.0
        previous = self._previous_yaw_potential
        current = None if terminal else self._yaw_potential(infos["agent_0"])
        self._previous_yaw_potential = current
        if previous is None:
            return 0.0
        next_potential = 0.0 if current is None else current
        return self.yaw_shaping * (self.gamma * next_potential - previous)

    def step(self, actions: dict[str, Any]):
        if not self.agents:
            return {}, {}, {}, {}, {}
        obs, _, terminations, truncations, infos = self.env.step(actions)
        if not infos:
            self._round_done = True
            return {}, {}, {}, {}, {}
        self._validate_and_annotate(infos)

        if any(
            info.get("recovery") or _reset_info(info) is not None
            for info in infos.values()
        ):
            self._round_done = True
            for info in infos.values():
                info["hide_and_seek_outcome_code"] = self.outcome_codes["invalid"]
            return obs, dict.fromkeys(infos, 0.0), terminations, truncations, infos

        self._update_rocket_shots(infos)
        for info in infos.values():
            info["hide_and_seek_rocket_shots"] = self._rocket_shots

        acted_agents = list(infos)
        died = {}
        for agent in acted_agents:
            current = float(infos[agent]["DEATHCOUNT"])
            died[agent] = bool(infos[agent].get("just_died", False)) or (
                current > self._previous_deaths[agent]
            )
            self._previous_deaths[agent] = current

        shooter_died = died["agent_0"]
        hider_died = died["agent_1"]
        timed_out = bool(truncations) and all(truncations.values())
        budget_spent = float(infos["agent_0"].get(_HS_ROUND_OVER, 0.0) or 0.0) > 0
        dealt = self._shooter_damage_delta(infos)
        rewards = {agent: 0.0 for agent in acted_agents}

        if shooter_died and hider_died:
            outcome = "draw"
        elif hider_died:
            outcome = "shooter_win" if dealt > 0.0 else "hider_suicide"
            rewards = {"agent_0": self.win_reward, "agent_1": -self.win_reward}
        elif shooter_died:
            outcome = "hider_win"
            rewards = {"agent_0": -self.win_reward, "agent_1": self.win_reward}
        elif timed_out or budget_spent:
            outcome = "hider_escape"
            rewards = {"agent_0": -self.win_reward, "agent_1": self.win_reward}
        else:
            outcome = "ongoing"

        shaped = self._damage_shaping(dealt)
        shaped["agent_0"] += self._yaw_shaping(infos, terminal=outcome != "ongoing")
        for agent in acted_agents:
            rewards[agent] = float(rewards.get(agent, 0.0)) + shaped.get(agent, 0.0)

        if shooter_died or hider_died or (budget_spent and not timed_out):
            terminations = {agent: True for agent in acted_agents}
            truncations = {agent: False for agent in acted_agents}
        for info in infos.values():
            info["hide_and_seek_outcome_code"] = self.outcome_codes[outcome]
        if outcome != "ongoing":
            self._round_done = True

        return obs, rewards, terminations, truncations, infos


class HealthGatheringRewardWrapper(BaseParallelWrapper):
    """Medkit pickup bonus and death penalty for ``health_gathering_multi_agent``."""

    def __init__(
        self,
        env: ParallelEnv,
        *,
        death_penalty: float = -10.0,
        medkit_reward: float = 1.0,
        health_key: str = "HEALTH",
        dead_key: str = "DEAD",
    ) -> None:
        super().__init__(env)
        self.death_penalty = death_penalty
        self.medkit_reward = medkit_reward
        self.health_key = health_key
        self.dead_key = dead_key
        self.prev_health: dict[str, float | None] = {}

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        self.prev_health = {a: infos[a][self.health_key] for a in infos}
        for info in infos.values():
            info["death_penalty"] = 0.0
        return obs, infos

    def step(self, actions: dict[str, Any]):
        obs, rewards, terminations, truncations, infos = self.env.step(actions)
        if not infos:
            return obs, rewards, terminations, truncations, infos

        for agent, info in infos.items():
            reset_info = _reset_info(info)
            if reset_info is not None:
                self.prev_health[agent] = reset_info.get(
                    self.health_key, self.prev_health.get(agent)
                )

            r = rewards[agent]
            h_cur = info.get(self.health_key, 0.0)
            h_prev = self.prev_health.get(agent, h_cur)

            if h_prev is not None and h_cur > h_prev:
                r += self.medkit_reward

            died = bool(info["just_died"])
            penalty = self.death_penalty if died else 0.0
            r += penalty
            info["death_penalty"] = penalty

            rewards[agent] = r
            self.prev_health[agent] = h_cur

        return obs, rewards, terminations, truncations, infos


class RemedyRushRewardWrapper(BaseParallelWrapper):
    """Health gain minus armor gain shaping for ``remedy_rush_multi_agent``."""

    def __init__(
        self,
        env: ParallelEnv,
        *,
        health_key: str = "HEALTH",
        armor_key: str = "ARMOR",
    ) -> None:
        super().__init__(env)
        self.health_key = health_key
        self.armor_key = armor_key
        self.prev_health: dict[str, float | None] = {}
        self.prev_armor: dict[str, float | None] = {}

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        self.prev_health = {a: infos[a].get(self.health_key, 0.0) for a in infos}
        self.prev_armor = {a: infos[a].get(self.armor_key, 0.0) for a in infos}
        return obs, infos

    def step(self, actions: dict[str, Any]):
        obs, rewards, terminations, truncations, infos = self.env.step(actions)
        if not infos:
            return obs, rewards, terminations, truncations, infos

        for agent, info in infos.items():
            reset_info = _reset_info(info)
            if reset_info is not None:
                self.prev_health[agent] = reset_info.get(
                    self.health_key, self.prev_health.get(agent)
                )
                self.prev_armor[agent] = reset_info.get(
                    self.armor_key, self.prev_armor.get(agent)
                )

            r = rewards[agent]
            h_cur = info.get(self.health_key, 0.0)
            h_prev = self.prev_health.get(agent, h_cur)
            armor_cur = info.get(self.armor_key, 0.0)
            armor_prev = self.prev_armor.get(agent, armor_cur)

            r += h_cur - (0.0 if h_prev is None else h_prev)
            r -= armor_cur - (0.0 if armor_prev is None else armor_prev)

            rewards[agent] = r
            self.prev_health[agent] = h_cur
            self.prev_armor[agent] = armor_cur

        return obs, rewards, terminations, truncations, infos


class PitfallRewardWrapper(BaseParallelWrapper):
    """Forward progress shaping on ``POSITION_X`` for ``pitfall_multi_agent``."""

    def __init__(
        self,
        env: ParallelEnv,
        *,
        scaler: float = 0.01,
        death_penalty: float = -1.0,
        keep_lb: bool = True,
        goal_x: float | None = None,
        goal_reward: float = 10.0,
        pos_key: str = "POSITION_X",
        dead_key: str = "DEAD",
        x_start: float = 32.0,
    ) -> None:
        super().__init__(env)
        self.scaler = float(scaler)
        self.death_penalty = float(death_penalty)
        self.keep_lb = bool(keep_lb)
        self.goal_x = goal_x
        self.goal_reward = float(goal_reward)
        self.pos_key = pos_key
        self.dead_key = dead_key
        self.x_start = float(x_start)

        self._prev_x: dict[str, float | None] = {}
        self._best_x: dict[str, float] = {}
        self._goal_given: dict[str, bool] = {}

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        self._prev_x = {a: infos[a].get(self.pos_key, None) for a in infos}
        self._best_x = {
            a: (self._prev_x[a] if self._prev_x[a] is not None else -np.inf)
            for a in infos
        }
        self._goal_given = {a: False for a in infos}
        return obs, infos

    def step(self, actions: dict[str, Any]):
        obs, base_rewards, terminations, truncations, infos = self.env.step(actions)
        if not infos:
            return obs, base_rewards, terminations, truncations, infos

        shaped: dict[str, float] = {}
        for agent, info in infos.items():
            reset_info = _reset_info(info)
            if reset_info is not None:
                reset_x = reset_info.get(self.pos_key, None)
                self._prev_x[agent] = reset_x
                self._best_x[agent] = reset_x if reset_x is not None else self.x_start
                self._goal_given[agent] = False

            r = float(base_rewards.get(agent, 0.0))
            x_cur = info.get(self.pos_key, None)
            x_prev = self._prev_x.get(agent, None)

            if x_prev is not None and x_cur is not None:
                if self.keep_lb:
                    best = self._best_x.get(agent, -np.inf)
                    inc = max(0.0, x_cur - max(best, x_prev))
                    if inc > 0:
                        r += self.scaler * inc
                    self._best_x[agent] = max(best, x_cur)
                else:
                    dx = max(0.0, x_cur - x_prev)
                    if dx > 0:
                        r += self.scaler * dx

            just_died = bool(info.get("just_died", False))
            dead_now = bool(info.get(self.dead_key, 0))
            if just_died or (dead_now and not just_died):
                r += self.death_penalty
                self._best_x[agent] = self.x_start

            if self.goal_x is not None and not self._goal_given.get(agent, False):
                if x_cur is not None and x_cur > float(self.goal_x):
                    r += self.goal_reward
                    self._goal_given[agent] = True

            shaped[agent] = r
            self._prev_x[agent] = x_cur

        return obs, shaped, terminations, truncations, infos
