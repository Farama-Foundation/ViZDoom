"""PettingZoo environment recipes for the multi-agent experiments."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from pathlib import Path
from typing import Any

from pettingzoo import ParallelEnv

import vizdoom as vzd
from paper_repro.marl.envs.modalities.audio import (
    AUDIO_BUFFER_TICS,
    AudioSpectrogramWrapper,
)
from paper_repro.marl.envs.modalities.vector import (
    SCENARIO_VECTOR_OBS,
    VectorObsSpec,
    VectorStateObservationWrapper,
)
from paper_repro.marl.envs.scenarios import (
    COMMUNICATION_SCENARIOS,
    NO_CHAT_SCENARIOS,
    SCENARIOS,
    ScenarioSpec,
    list_scenarios,
)
from paper_repro.marl.envs.wrappers.common import (
    InternalInfoFilter,
    SharedRewardWrapper,
)
from vizdoom.pettingzoo_wrapper import VizdoomParallelEnv
from vizdoom.pettingzoo_wrapper.core.base_env import (
    DEFAULT_RESPAWN_DELAY,
    apply_wrapper,
)


__all__ = [
    "AudioSpectrogramWrapper",
    "COMMUNICATION_SCENARIOS",
    "NO_CHAT_SCENARIOS",
    "SCENARIOS",
    "SCENARIO_VECTOR_OBS",
    "InternalInfoFilter",
    "ScenarioSpec",
    "SharedRewardWrapper",
    "VectorObsSpec",
    "VectorStateObservationWrapper",
    "VizdoomParallelEnv",
    "list_scenarios",
    "make",
]


def make(
    *,
    scenario: str | None = None,
    config_file: str | None = None,
    num_agents: int = 2,
    resolution: str = "160X120",
    timeout: int | None = None,
    barrier_timeout: float | None = None,
    skip_frames: int = 1,
    frame_stack: int = 1,
    async_mode: bool = False,
    host_address: str = "127.0.0.1",
    port: int = 5029,
    slot_index: int = 0,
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
    player_colorsets: Sequence[int] | None = None,
    respawn_delay: int = DEFAULT_RESPAWN_DELAY,
    extra_game_variables: Sequence[vzd.GameVariable] | None = None,
    apply_scenario_wrapper: bool = True,
    wrapper_kwargs: dict[str, Any] | None = None,
    wrappers: Sequence[Callable[[ParallelEnv], ParallelEnv]] | None = None,
    reward_mode: str = "individual",
    shared_reward_agg: str = "sum",
    vector_obs: bool | VectorObsSpec = False,
) -> ParallelEnv:
    """Create a ViZDoom PettingZoo ``ParallelEnv``.

    Supports three explicit modes:
      1. ``scenario="<name>"`` — uses a built-in recipe from ``SCENARIOS``.
      2. ``config_file="/path/to/custom.cfg"`` — creates a raw custom multiplayer env.
      3. Both ``scenario`` and ``config_file`` — uses the scenario's recipe with a custom ``.cfg``.

    Wrapper order:
      1. ``VizdoomParallelEnv`` with spectrogram conversion when audio is enabled
      2. Built-in scenario wrapper (if ``apply_scenario_wrapper=True``)
      3. User ``wrappers`` (in given order)
      4. ``SharedRewardWrapper`` (if ``reward_mode == "shared"``)
      5. ``VectorStateObservationWrapper`` (if ``vector_obs`` is enabled)
      6. ``InternalInfoFilter``
    """
    if scenario is None and config_file is None:
        raise ValueError("Either 'scenario' or 'config_file' must be provided")

    spec: ScenarioSpec | None = None
    scenario_key: str | None = None
    if scenario is not None:
        scenario_key = scenario.lower()
        spec = SCENARIOS.get(scenario_key)
        if spec is None:
            raise ValueError(
                f"Unknown scenario {scenario!r}. Available scenarios: {list_scenarios()}"
            )
        if (
            spec.required_num_agents is not None
            and num_agents != spec.required_num_agents
        ):
            raise ValueError(
                f"{scenario_key} requires exactly {spec.required_num_agents} agents, "
                f"got {num_agents}"
            )
        if spec.require_sync and async_mode:
            raise ValueError(f"{scenario_key} requires synchronous play")

    cfg_path = (
        Path(config_file)
        if config_file is not None
        else (spec.resolve_config_path() if spec is not None else None)
    )
    assert cfg_path is not None
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Scenario config file not found: {cfg_path}")

    if reward_mode not in ("individual", "shared"):
        raise ValueError(
            f"reward_mode must be 'individual' or 'shared', got {reward_mode!r}"
        )

    if wrapper_kwargs and (
        not apply_scenario_wrapper or spec is None or spec.wrapper_builder is None
    ):
        raise ValueError(
            "wrapper_kwargs was provided, but no built-in scenario wrapper is being applied"
        )

    resolved_vector_spec: VectorObsSpec | None = None
    if isinstance(vector_obs, VectorObsSpec):
        resolved_vector_spec = vector_obs
    elif vector_obs:
        resolved_vector_spec = None if spec is None else spec.vector_obs
        if resolved_vector_spec is None:
            raise ValueError(
                f"vector_obs=True but scenario {scenario_key!r} has no default VectorObsSpec; "
                "pass an explicit VectorObsSpec instance instead."
            )

    resolved_colorsets = (
        player_colorsets
        if player_colorsets is not None
        else (None if spec is None else spec.player_colorsets)
    )

    env: ParallelEnv = VizdoomParallelEnv(
        config_file=str(cfg_path),
        num_agents=num_agents,
        resolution=resolution,
        timeout=timeout,
        barrier_timeout=barrier_timeout,
        skip_frames=skip_frames,
        frame_stack=frame_stack,
        async_mode=async_mode,
        host_address=host_address,
        port=port,
        slot_index=slot_index,
        netmode=netmode,
        ticrate=ticrate,
        render_mode=render_mode,
        seed=seed,
        verbose=verbose,
        daemon=daemon,
        available_buttons=available_buttons,
        privileged_info=privileged_info,
        continuous_actions=continuous_actions,
        audio_observations=audio_observations,
        audio_sampling_rate=vzd.SamplingRate.SR_22050,
        audio_buffer_size=AUDIO_BUFFER_TICS,
        player_colorsets=resolved_colorsets,
        respawn_delay=respawn_delay,
        extra_game_variables=extra_game_variables,
    )

    try:
        if env.audio_observations:
            env = AudioSpectrogramWrapper(env)
        if (
            apply_scenario_wrapper
            and spec is not None
            and spec.wrapper_builder is not None
        ):
            env = apply_wrapper(env, spec.wrapper_builder, **(wrapper_kwargs or {}))

        if wrappers:
            for wrapper in wrappers:
                env = apply_wrapper(env, wrapper)

        if reward_mode == "shared":
            env = SharedRewardWrapper(env, agg=shared_reward_agg)

        if resolved_vector_spec is not None:
            env = VectorStateObservationWrapper(env, resolved_vector_spec)

        return InternalInfoFilter(env)
    except BaseException:
        env.close()
        raise
