"""Shared base class and DoomGame configuration helper for ViZDoom PettingZoo envs."""

from __future__ import annotations

import math
import time
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pygame
from gymnasium import spaces
from pettingzoo import ParallelEnv

import vizdoom as vzd
from vizdoom.pettingzoo_wrapper.core.utils import (
    Observation,
    concatenate_observations,
    discover_config,
    get_screen_resolution,
    parse_hw,
)


# Policy-facing limit for raw delta actions (native ViZDoom view-angle degrees).
RAW_DELTA_ACTION_LIMIT = 180.0

# Default multiplayer respawn delay in seconds (viz_respawn_delay is scaled by ticrate).
DEFAULT_RESPAWN_DELAY = 2

# Synchronized ACS setup tics run immediately after new_episode().
RESET_SETTLE_TICS = 35

_VALID_RENDER_MODES = (None, "human", "rgb_array")


def apply_wrapper(env: ParallelEnv, wrapper, **kwargs) -> ParallelEnv:
    """Keep the current environment available for cleanup until validation succeeds."""
    candidate = wrapper(env, **kwargs)
    if not isinstance(candidate, ParallelEnv):
        raise TypeError(
            f"Wrapper {wrapper!r} must return a ParallelEnv, got {type(candidate).__name__}"
        )
    return candidate


def encode_env_action(
    agent_action: Any,
    available_buttons: tuple[vzd.Button, ...] | list[vzd.Button],
    continuous: bool = False,
) -> list[float]:
    """Convert a PettingZoo agent action into a ViZDoom per-button float list.

    For binary-only scenarios with ``continuous=False``, accepts a discrete bitmask
    integer in ``[0, 2**len(available_buttons))``. Otherwise accepts a per-button
    vector (binary buttons thresholded at ``0.5``, delta buttons passed through).
    """
    if not continuous and not any(
        vzd.is_delta_button(button) for button in available_buttons
    ):
        raw_arr = np.asarray(agent_action).reshape(-1)
        if raw_arr.size != 1:
            raise ValueError(f"expected one discrete action, got {raw_arr.size} values")
        scalar = raw_arr[0].item()
        if isinstance(scalar, bool):
            raise ValueError("discrete action must be an integer, not bool")
        if isinstance(scalar, (int, np.integer)):
            action = int(scalar)
        elif isinstance(scalar, (float, np.floating)):
            if not math.isfinite(float(scalar)) or not float(scalar).is_integer():
                raise ValueError(f"discrete action must be an integer, got {scalar!r}")
            action = int(scalar)
        else:
            raise ValueError(f"invalid discrete action: {agent_action!r}")
        action_count = 1 << len(available_buttons)
        if not 0 <= action < action_count:
            raise ValueError(f"discrete action must be in [0, {action_count})")
        return [float((action >> index) & 1) for index in range(len(available_buttons))]

    raw = np.asarray(agent_action, dtype=np.float32).reshape(-1)
    if raw.size != len(available_buttons):
        raise ValueError(
            f"expected {len(available_buttons)} raw button values, got {raw.size}"
        )
    encoded = raw.copy()
    binary_indices = [
        index
        for index, button in enumerate(available_buttons)
        if not vzd.is_delta_button(button)
    ]
    if binary_indices:
        encoded[binary_indices] = (raw[binary_indices] >= 0.5).astype(np.float32)
    return encoded.tolist()


def configure_doom_game(
    *,
    config_path: str,
    resolution: str,
    ticrate: int,
    async_mode: bool,
    timeout: int | None,
    seed: int | None,
    is_host: bool,
    num_agents: int,
    host_address: str,
    port: int,
    netmode: int,
    agent_idx: int,
    available_buttons: Sequence[vzd.Button] | None = None,
    privileged_info: bool = False,
    audio_observations: bool | None = None,
    audio_sampling_rate: vzd.SamplingRate | None = None,
    audio_buffer_size: int | None = None,
    player_colorsets: Sequence[int] | None = None,
    respawn_delay: int = DEFAULT_RESPAWN_DELAY,
    extra_game_variables: Sequence[vzd.GameVariable] | None = None,
) -> vzd.DoomGame:
    """Create and configure a ``DoomGame`` instance without calling ``game.init()``."""
    game = vzd.DoomGame()
    game.load_config(config_path)

    if audio_observations is not None:
        game.set_audio_buffer_enabled(audio_observations)
    if audio_sampling_rate is not None:
        game.set_audio_sampling_rate(audio_sampling_rate)
    if audio_buffer_size is not None:
        game.set_audio_buffer_size(audio_buffer_size)

    # Worker frame reader expects planar (C, H, W) buffers.
    game.set_screen_format(vzd.ScreenFormat.CRCGCB)

    if available_buttons is not None:
        game.set_available_buttons(list(available_buttons))
    if extra_game_variables:
        for variable in extra_game_variables:
            game.add_available_game_variable(variable)

    game.set_window_visible(False)
    game.set_screen_resolution(get_screen_resolution(resolution))
    game.set_ticrate(ticrate)
    game.set_mode(vzd.Mode.ASYNC_PLAYER if async_mode else vzd.Mode.PLAYER)
    if privileged_info:
        game.set_objects_info_enabled(True)
    if timeout is not None:
        game.set_episode_timeout(timeout)
    if seed is not None:
        game.set_seed(int(seed))
    if is_host:
        game.add_game_args(
            f"-host {num_agents} -port {port} -netmode {netmode} "
            "+timelimit 0 +sv_noautoaim 1 +sv_nocrouch 1 +sv_nofreelook 1 "
            f"+sv_forcerespawn 1 +viz_respawn_delay {int(respawn_delay)} "
            "+viz_connect_timeout 60"
        )
    else:
        game.add_game_args(
            f"-join {host_address}:{port} -netmode {netmode} +viz_connect_timeout 60"
        )

    if player_colorsets is not None:
        if len(player_colorsets) != num_agents:
            raise ValueError(
                f"player_colorsets length ({len(player_colorsets)}) must match num_agents ({num_agents})"
            )
        colorset = int(player_colorsets[agent_idx])
    else:
        colorset = agent_idx
    game.add_game_args(f"+name Player{agent_idx} +colorset {colorset}")
    return game


class VizdoomParallelEnvBase(ParallelEnv):
    """Abstract base for multi-agent ViZDoom PettingZoo environments.

    Handles spaces, action encoding, frame stacking, global state, and rendering.
    Subclasses implement ``reset()``, ``step()``, and ``close()``.
    """

    metadata = {
        "render_modes": ["human", "rgb_array"],
        "name": "vizdoom_v0",
        "is_parallelizable": True,
    }

    def __init__(
        self,
        *,
        config_file: str | Path,
        num_agents: int = 2,
        resolution: str = "160X120",
        timeout: int | None = None,
        skip_frames: int = 1,
        frame_stack: int = 1,
        async_mode: bool = False,
        host_address: str = "127.0.0.1",
        port: int = 5029,
        netmode: int = 0,
        ticrate: int = vzd.DEFAULT_TICRATE,
        render_mode: str | None = None,
        seed: int | None = None,
        verbose: bool = False,
        daemon: bool = True,
        available_buttons: Sequence[vzd.Button] | None = None,
        privileged_info: bool = False,
        continuous_actions: bool = False,
        audio_observations: bool | None = None,
        audio_sampling_rate: vzd.SamplingRate | None = None,
        audio_buffer_size: int | None = None,
        player_colorsets: Sequence[int] | None = None,
        respawn_delay: int = DEFAULT_RESPAWN_DELAY,
        extra_game_variables: Sequence[vzd.GameVariable] | None = None,
    ) -> None:
        if isinstance(num_agents, bool) or int(num_agents) < 1:
            raise ValueError(f"num_agents must be >= 1, got {num_agents!r}")
        if skip_frames is None or isinstance(skip_frames, bool) or int(skip_frames) < 1:
            raise ValueError(
                f"skip_frames must be an integer >= 1, got {skip_frames!r}"
            )
        if isinstance(frame_stack, bool) or int(frame_stack) < 1:
            raise ValueError(
                f"frame_stack must be an integer >= 1, got {frame_stack!r}"
            )
        if render_mode not in _VALID_RENDER_MODES:
            raise ValueError(
                f"render_mode must be one of {_VALID_RENDER_MODES}, got {render_mode!r}"
            )
        if timeout is not None:
            if isinstance(timeout, bool) or int(timeout) <= RESET_SETTLE_TICS:
                raise ValueError(
                    f"timeout must be > {RESET_SETTLE_TICS} tics (reset settling window), "
                    f"got {timeout!r}"
                )
        if player_colorsets is not None and len(player_colorsets) != int(num_agents):
            raise ValueError(
                f"player_colorsets length ({len(player_colorsets)}) must match num_agents ({num_agents})"
            )

        if not Path(config_file).is_file():
            raise FileNotFoundError(f"Config file not found: {config_file}")
        self.config_file = str(config_file)
        self._num_agents = int(num_agents)
        self.host_address = host_address
        self.port = int(port)
        self.resolution = resolution
        self.netmode = int(netmode)
        self.async_mode = bool(async_mode)
        self.ticrate = int(ticrate)
        self._timeout = int(timeout) if timeout is not None else None
        self._skip_frames = int(skip_frames)
        self.frame_stack = int(frame_stack)
        self.render_mode = render_mode
        self._ext_seed = seed
        self.verbose = bool(verbose)
        self.daemon = bool(daemon)
        self.privileged_info = bool(privileged_info)
        self.continuous_actions = bool(continuous_actions)
        self.player_colorsets = (
            None
            if player_colorsets is None
            else tuple(int(c) for c in player_colorsets)
        )
        self.respawn_delay = int(respawn_delay)
        self.extra_game_variables = (
            tuple(extra_game_variables) if extra_game_variables else ()
        )

        self.possible_agents: list[str] = [
            f"agent_{i}" for i in range(self._num_agents)
        ]
        self.agents: list[str] = self.possible_agents[:]

        probe = discover_config(
            self.config_file, audio_sampling_rate=audio_sampling_rate
        )
        resolved_buttons = (
            probe.available_buttons
            if available_buttons is None
            else tuple(available_buttons)
        )
        self.audio_sampling_rate = probe.audio_sampling_rate
        self._sampling_rate_override = audio_sampling_rate
        self.audio_buffer_size = (
            probe.audio_buffer_size if audio_buffer_size is None else audio_buffer_size
        )
        if not isinstance(self.audio_buffer_size, int) or self.audio_buffer_size < 1:
            raise ValueError("audio_buffer_size must be a positive integer")
        self.audio_observations = (
            probe.audio_buffer_enabled
            if audio_observations is None
            else audio_observations
        )
        self.notifications_buffer_enabled = probe.notifications_buffer_enabled

        if len(set(resolved_buttons)) != len(resolved_buttons):
            raise ValueError("available_buttons must not contain duplicate buttons")
        self.available_buttons = resolved_buttons

        self._delta_indices = [
            i
            for i, button in enumerate(self.available_buttons)
            if vzd.is_delta_button(button)
        ]
        self._binary_indices = [
            i
            for i, button in enumerate(self.available_buttons)
            if not vzd.is_delta_button(button)
        ]
        self._delta_count = len(self._delta_indices)
        self._binary_count = len(self._binary_indices)
        self._act_len = self._delta_count + self._binary_count
        self._action_space = (
            self._continuous_space()
            if self._delta_count or self.continuous_actions
            else spaces.Discrete(1 << self._binary_count)
        )

        w, h = parse_hw(resolution)
        self._raw_obs_shape = (h, w, 3)
        self._obs_shape = (h, w, 3 * self.frame_stack)
        self._observation_space: spaces.Space = spaces.Box(
            0, 255, shape=self._obs_shape, dtype=np.uint8
        )
        if self.audio_observations:
            samples = int(
                self.audio_sampling_rate / vzd.DEFAULT_TICRATE * self.audio_buffer_size
            )
            self._raw_audio_shape = (samples, 2)
            self._audio_obs_shape = (samples, 2 * self.frame_stack)
            self._observation_space = spaces.Dict(
                observation=self._observation_space,
                audio=spaces.Box(
                    -32768, 32767, shape=self._audio_obs_shape, dtype=np.int16
                ),
            )

        self._last_frames: dict[str, Observation] = {}
        self._frame_history: dict[str, list[Observation]] = {}
        self._screen: pygame.Surface | None = None

    # ------------- space helpers -------------

    def _continuous_space(self) -> spaces.Space:
        low = np.zeros((self._act_len,), dtype=np.float32)
        high = np.ones((self._act_len,), dtype=np.float32)
        for button_index in self._delta_indices:
            low[button_index] = -RAW_DELTA_ACTION_LIMIT
            high[button_index] = RAW_DELTA_ACTION_LIMIT
        return spaces.Box(low, high, dtype=np.float32)

    def action_space(self, agent: str) -> spaces.Space:
        return self._action_space

    def observation_space(self, agent: str) -> spaces.Space:
        return self._observation_space

    @property
    def state_space(self) -> spaces.Space:
        capacity = len(self.possible_agents)
        if self.audio_observations:
            assert isinstance(self._observation_space, spaces.Dict)
            fields = {}
            for key, space in self._observation_space.spaces.items():
                assert space.shape is not None
                fields[key] = spaces.Box(
                    int(space.low.min()),
                    int(space.high.max()),
                    shape=(*space.shape[:-1], space.shape[-1] * capacity),
                    dtype=space.dtype,
                )
            return spaces.Dict(fields)
        return spaces.Box(
            0,
            255,
            shape=(*self._obs_shape[:2], self._obs_shape[2] * capacity),
            dtype=np.uint8,
        )

    def state_observation(self, agent: str) -> Observation:
        obs = self._last_frames.get(agent)
        if obs is None:
            if self.audio_observations:
                assert isinstance(self._observation_space, spaces.Dict)
                return {
                    key: np.zeros(space.shape, dtype=space.dtype)
                    for key, space in self._observation_space.spaces.items()
                }
            return np.zeros(self._obs_shape, dtype=np.uint8)
        return obs

    def state(self) -> Observation:
        return concatenate_observations(
            [self.state_observation(agent) for agent in self.possible_agents],
        )

    # ------------- action encoding -------------

    def _noop_action(self):
        """Build a valid 'do nothing' action matching ``self._action_space``."""
        if isinstance(self._action_space, spaces.Discrete):
            return 0
        return np.zeros((self._act_len,), dtype=np.float32)

    def _encode_env_action(self, agent_action: Any) -> list[float]:
        return encode_env_action(
            agent_action, self.available_buttons, continuous=self.continuous_actions
        )

    def _stack_observations(
        self, observations: dict[str, Observation], *, reset: bool
    ) -> dict[str, Observation]:
        stacked = {}
        for agent, frame in observations.items():
            if reset or agent not in self._frame_history:
                self._frame_history[agent] = [frame] * self.frame_stack
            else:
                self._frame_history[agent] = [
                    *self._frame_history[agent][1:],
                    frame,
                ]
            stacked[agent] = concatenate_observations(self._frame_history[agent])
        self._last_frames = dict(stacked)
        return stacked

    # ------------------- rendering -------------------

    def rgb_observation(self, observation: Observation) -> np.ndarray:
        """Extract newest RGB frame for rendering."""
        if isinstance(observation, dict):
            observation = observation["observation"]
        start = observation.shape[-1] - self._raw_obs_shape[-1]
        return observation[..., start : start + 3]

    def render(self) -> np.ndarray | None:
        if self.render_mode is None or not self._last_frames:
            return None
        agents_to_render = self.agents or self.possible_agents
        frames = [
            self.rgb_observation(self._last_frames[a])
            for a in agents_to_render
            if a in self._last_frames
        ]
        if not frames:
            return None
        h, w = frames[0].shape[:2]
        cols = min(self._num_agents, max(1, 1920 // w))
        rows = math.ceil(self._num_agents / cols)
        total_w, total_h = cols * w, rows * h

        if self.render_mode == "human":
            if self._screen is None or self._screen.get_size() != (total_w, total_h):
                pygame.init()
                self._screen = pygame.display.set_mode((total_w, total_h))
                pygame.display.set_caption("ViZDoom Multi-Agent")
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    self.close()
                    return None
            for i, frame in enumerate(frames):
                col, row = i % cols, i // cols
                surf = pygame.surfarray.make_surface(frame.swapaxes(0, 1))
                self._screen.blit(surf, (col * w, row * h))
            pygame.display.flip()
            time.sleep(0.01)
            return None
        else:  # rgb_array
            ch = frames[0].shape[2]
            canvas = np.zeros((total_h, total_w, ch), dtype=frames[0].dtype)
            for i, frame in enumerate(frames):
                col, row = i % cols, i // cols
                x, y = col * w, row * h
                canvas[y : y + h, x : x + w] = frame
            return canvas
