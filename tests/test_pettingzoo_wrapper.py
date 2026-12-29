# Tests for PettingZoo wrapper.
# This test can be run as Python script or via PyTest.

import inspect
import itertools
import os
from types import SimpleNamespace
from typing import Optional
from unittest.mock import Mock

import numpy as np
import pytest


if os.name != "posix":
    pytest.skip("ViZDoom PettingZoo backend requires POSIX", allow_module_level=True)

pytest.importorskip("pettingzoo")

from pettingzoo import ParallelEnv  # noqa: E402
from pettingzoo.test import parallel_api_test  # noqa: E402

import vizdoom as vzd  # noqa: E402
from vizdoom import pettingzoo_wrapper  # noqa: E402
from vizdoom import Button, GameVariable  # noqa: E402
from vizdoom.pettingzoo_wrapper.core import base_env as base_env_common  # noqa: E402
from vizdoom.pettingzoo_wrapper.core import parallel_env as backend  # noqa: E402
from vizdoom.pettingzoo_wrapper.core.parallel_env import (  # noqa: E402
    _settle_game_after_reset,
)


_CFG = os.path.join(vzd.scenarios_path, "health_gathering_multi_agent.cfg")
_PORTS = itertools.count(50290, 1000)


def _make_test_env(seed: Optional[int] = None, **kwargs):
    return pettingzoo_wrapper.make(
        config_file=_CFG,
        num_agents=2,
        resolution="160X120",
        timeout=300,
        barrier_timeout=10.0,
        skip_frames=1,
        async_mode=False,
        ticrate=35,
        seed=seed,
        port=next(_PORTS),
        verbose=False,
        **kwargs,
    )


@pytest.mark.parametrize("audio,stack", [(False, 1), (True, 1), (True, 3)])
def test_pettingzoo_parallel_api(audio, stack):
    env = _make_test_env(
        seed=123,
        audio_observations=audio,
        frame_stack=stack,
        audio_sampling_rate=vzd.SamplingRate.SR_22050,
        audio_buffer_size=2,
    )
    try:
        parallel_api_test(env, num_cycles=25)
        obs, _ = env.reset(seed=123)
        assert env.state_space.contains(env.state())
        for agent, frame in obs.items():
            assert env.observation_space(agent).contains(frame)
            if audio:
                assert frame["audio"].shape == (1260, 2 * stack)
                assert frame["audio"].dtype == np.int16
    finally:
        env.close()


def test_pettingzoo_parallel_seed():
    # Peer-to-peer timing can change when the client applies a movement command.
    env1 = _make_test_env(netmode=1)
    env2 = _make_test_env(netmode=1)
    try:
        rng = np.random.default_rng(42)
        obs1, infos1 = env1.reset(seed=42)
        obs2, infos2 = env2.reset(seed=42)
        assert infos1 == infos2
        assert all(info["recovery"] is False for info in infos1.values())
        for agent in env1.possible_agents:
            np.testing.assert_array_equal(obs1[agent], obs2[agent])
        steps = 0
        while env1.agents and steps < 10:
            assert env1.agents == env2.agents
            actions = {
                a: int(rng.integers(env1.action_space(a).n)) for a in env1.agents
            }
            obs1, rewards1, terms1, truncs1, infos1 = env1.step(actions)
            obs2, rewards2, terms2, truncs2, infos2 = env2.step(actions)
            for agent in actions:
                np.testing.assert_array_equal(obs1[agent], obs2[agent])
            assert rewards1 == rewards2
            assert terms1 == terms2 == dict.fromkeys(actions, False)
            assert truncs1 == truncs2 == dict.fromkeys(actions, False)
            assert infos1 == infos2
            assert all(info["recovery"] is False for info in infos1.values())
            steps += 1
        assert steps == 10
    finally:
        env1.close()
        env2.close()


def test_peer_to_peer_seed_reset(monkeypatch):
    launched = []

    def spawn(env):
        launched.append((env.netmode, env.debug_status()["seed"]))
        env._parent_conn = Mock()

    monkeypatch.setattr(
        backend.VizdoomParallelEnv, "_spawn_agent_worker_process", spawn
    )
    env = _make_test_env(seed=17)
    monkeypatch.setattr(
        env,
        "_recv_message",
        lambda **kwargs: {"infos": {a: {} for a in env.possible_agents}},
    )
    try:
        for seed in (17, 42, 42):
            env.agents = []
            obs, _ = env.reset(seed=seed)
            assert env.agents == env.possible_agents
            assert all(env.observation_space(a).contains(obs[a]) for a in env.agents)
        assert launched == [(0, 17), (0, 42)]
    finally:
        env.close()


def test_base_env_exposes_direct_continuous_button_vector():
    env = base_env_common.VizdoomParallelEnvBase(
        available_buttons=[
            Button.TURN_LEFT_RIGHT_DELTA,
            Button.MOVE_LEFT,
            Button.MOVE_RIGHT,
            Button.ATTACK,
        ],
        config_file=_CFG,
        num_agents=2,
        skip_frames=4,
    )

    action_space = env.action_space("agent_0")
    assert isinstance(action_space, base_env_common.spaces.Box)
    assert action_space.shape == (4,)
    assert env._encode_env_action(np.asarray([1.25, 0.2, 0.8, 0.49])) == [
        1.25,
        0.0,
        1.0,
        0.0,
    ]


def test_base_env_exposes_joint_categorical_binary_actions():
    env = base_env_common.VizdoomParallelEnvBase(
        available_buttons=[Button.MOVE_LEFT, Button.MOVE_RIGHT, Button.ATTACK],
        config_file=_CFG,
        num_agents=2,
        skip_frames=4,
    )

    action_space = env.action_space("agent_0")
    assert isinstance(action_space, base_env_common.spaces.Discrete)
    assert action_space.n == 8
    assert env._encode_env_action(0) == [0.0, 0.0, 0.0]
    assert env._encode_env_action(5) == [1.0, 0.0, 1.0]
    assert env._encode_env_action(7) == [1.0, 1.0, 1.0]


def test_base_env_continuous_actions_opt_in_for_binary_buttons():
    env = base_env_common.VizdoomParallelEnvBase(
        available_buttons=[Button.MOVE_LEFT, Button.MOVE_RIGHT, Button.ATTACK],
        config_file=_CFG,
        num_agents=2,
        skip_frames=4,
        continuous_actions=True,
    )

    action_space = env.action_space("agent_0")
    assert isinstance(action_space, base_env_common.spaces.Box)
    assert action_space.shape == (3,)
    np.testing.assert_array_equal(action_space.low, np.zeros(3))
    np.testing.assert_array_equal(action_space.high, np.ones(3))
    np.testing.assert_array_equal(env._noop_action(), np.zeros(3))
    assert env._encode_env_action(np.asarray([0.2, 0.5, 0.9])) == [0.0, 1.0, 1.0]


def test_base_env_uses_checkpoint_buttons_over_current_scenario():
    checkpoint_buttons = [
        Button.MOVE_LEFT,
        Button.MOVE_RIGHT,
        Button.TURN_LEFT,
        Button.TURN_RIGHT,
        Button.ATTACK,
    ]

    env = base_env_common.VizdoomParallelEnvBase(
        config_file=_CFG,
        num_agents=2,
        available_buttons=checkpoint_buttons,
    )

    assert env.available_buttons == tuple(checkpoint_buttons)
    assert env.action_space("agent_0").n == 32


def test_base_env_stacks_frames():
    env = base_env_common.VizdoomParallelEnvBase(
        available_buttons=[Button.ATTACK],
        config_file=_CFG,
        num_agents=1,
        resolution="4X3",
        frame_stack=4,
    )
    first = np.full((3, 4, 3), 1, dtype=np.uint8)
    second = np.full((3, 4, 3), 2, dtype=np.uint8)

    reset_obs = env._stack_observations({"agent_0": first}, reset=True)["agent_0"]
    step_obs = env._stack_observations({"agent_0": second}, reset=False)["agent_0"]

    assert env.observation_space("agent_0").shape == (3, 4, 12)
    assert np.array_equal(reset_obs, np.concatenate([first] * 4, axis=-1))
    assert np.array_equal(
        step_obs, np.concatenate([first, first, first, second], axis=-1)
    )


@pytest.mark.parametrize("frame_stack", [1, 3])
@pytest.mark.parametrize("audio", [False, True])
def test_base_env_modality_stacking_state_and_rendering(audio, frame_stack):
    env = base_env_common.VizdoomParallelEnvBase(
        config_file=_CFG,
        available_buttons=[Button.ATTACK],
        num_agents=2,
        resolution="4X3",
        frame_stack=frame_stack,
        render_mode="rgb_array",
        audio_observations=audio,
    )
    channels = {"observation": 3, "audio": 2} if audio else {"observation": 3}

    def modalities(observation):
        if audio:
            assert isinstance(observation, dict)
            assert set(observation) == set(channels)
            return observation
        assert isinstance(observation, np.ndarray)
        return {"observation": observation}

    def frame(value):
        result = {
            key: (
                np.full((1260, 2), -value, dtype=np.int16)
                if key == "audio"
                else np.full((3, 4, count), value + index, dtype=np.uint8)
            )
            for index, (key, count) in enumerate(channels.items())
        }
        return result if audio else result["observation"]

    assert env.state_space.contains(env.state())
    for value in modalities(env.state()).values():
        assert not value.any()
    first = {agent: frame(10 + index) for index, agent in enumerate(env.agents)}
    second = {agent: frame(20 + index) for index, agent in enumerate(env.agents)}
    reset_obs = env._stack_observations(first, reset=True)
    step_obs = env._stack_observations(second, reset=False)
    assert env.state_space.contains(env.state())
    for agent in env.agents:
        assert env.observation_space(agent).contains(step_obs[agent])
        for key, count in channels.items():
            reset_value = modalities(reset_obs[agent])[key]
            step_value = modalities(step_obs[agent])[key]
            assert step_value.shape == (
                *((1260,) if key == "audio" else (3, 4)),
                count * frame_stack,
            )
            np.testing.assert_array_equal(
                reset_value,
                np.concatenate([modalities(first[agent])[key]] * frame_stack, axis=-1),
            )
            np.testing.assert_array_equal(
                step_value,
                np.concatenate(
                    [modalities(first[agent])[key]] * (frame_stack - 1)
                    + [modalities(second[agent])[key]],
                    axis=-1,
                ),
            )
        np.testing.assert_array_equal(
            env.rgb_observation(step_obs[agent]),
            modalities(second[agent])["observation"],
        )
    for key, count in channels.items():
        state_value = modalities(env.state())[key]
        assert state_value.shape == (
            *((1260,) if key == "audio" else (3, 4)),
            count * frame_stack * 2,
        )
        np.testing.assert_array_equal(
            state_value,
            np.concatenate(
                [modalities(step_obs[agent])[key] for agent in env.agents], axis=-1
            ),
        )
    np.testing.assert_array_equal(
        env.render(),
        np.concatenate(
            [modalities(second[agent])["observation"] for agent in env.agents], axis=1
        ),
    )
    repeated = env._stack_observations(second, reset=True)
    for agent in env.agents:
        for key in channels:
            np.testing.assert_array_equal(
                modalities(repeated[agent])[key],
                np.concatenate([modalities(second[agent])[key]] * frame_stack, axis=-1),
            )


@pytest.mark.parametrize("audio", [False, True])
@pytest.mark.parametrize("notifications", [False, True])
def test_worker_transports_separate_modalities_and_copies_snapshots(
    monkeypatch, audio, notifications
):
    monkeypatch.setattr(
        backend.VizdoomParallelEnv, "_spawn_agent_worker_process", lambda self: None
    )
    env = backend.VizdoomParallelEnv(
        config_file=_CFG,
        available_buttons=[Button.ATTACK],
        num_agents=2,
        resolution="16X12",
        frame_stack=2,
        audio_observations=audio,
    )
    games = []

    def configure_game(**kwargs):
        assert kwargs["seed"] == 1 + kwargs["agent_idx"]
        assert kwargs["netmode"] == 0
        game = Mock()
        rgb = np.full((3, 12, 16), 10 + kwargs["agent_idx"], dtype=np.uint8)
        pcm = np.full((512, 2), 16000, dtype=np.int16)
        pcm[::2] *= -1
        game.get_state.return_value = SimpleNamespace(
            screen_buffer=rgb,
            audio_buffer=pcm,
            notifications_buffer=f"Player{kwargs['agent_idx']}: RED",
        )
        game.is_notifications_buffer_enabled.return_value = notifications
        game.get_available_game_variables.return_value = []
        game.get_available_buttons_size.return_value = 1
        game.is_player_dead.return_value = False
        game.is_episode_finished.return_value = False
        game.get_last_reward.return_value = 0.0
        games.append(game)
        return game

    def initialize(coordinator):
        coordinator._spawn_agent_worker_threads()
        coordinator._dispatch([backend._Task("init", port=5029)] * 2, 3)

    monkeypatch.setattr(backend, "configure_doom_game", configure_game)
    monkeypatch.setattr(
        backend._AgentWorkerCoordinator, "_initialize_agent_workers", initialize
    )
    coordinator = None
    names = [shm.name for shm in env._shms.values()]
    try:
        assert len(names) == (2 if audio else 1)
        assert len(set(names)) == len(names)
        if audio:
            assert env._shm_frames["observation"].shape == (2, 12, 16, 3)
            assert env._shm_frames["audio"].shape == (2, 1260, 2)
            assert not np.shares_memory(
                env._shm_frames["observation"], env._shm_frames["audio"]
            )
        else:
            assert env._shm_frames.shape == (2, 12, 16, 3)
        coordinator = backend._AgentWorkerCoordinator(
            config_path=env.config_file,
            resolution=env.resolution,
            timeout=None,
            skip_frames=1,
            num_agents=2,
            host_address=env.host_address,
            port=env.port,
            slot_index=0,
            async_mode=False,
            netmode=0,
            ticrate=35,
            seed=1,
            verbose=False,
            available_buttons=env.available_buttons,
            audio_observations=audio,
            frames=env._shm_frames,
        )
        parent_conn = Mock()
        env._parent_conn = parent_conn

        def receive(**kwargs):
            command = parent_conn.send.call_args.args[0]
            return (
                coordinator.reset()
                if command["cmd"] == "reset"
                else coordinator.step(command["actions"])
            )

        monkeypatch.setattr(env, "_recv_message", receive)
        observations, infos = env.reset()
        for index, agent in enumerate(env.agents):
            obs = observations[agent]
            assert env.observation_space(agent).contains(obs)
            if notifications:
                assert infos[agent]["notifications"] == [f"Player{index}: RED"]
            else:
                assert "notifications" not in infos[agent]
            rgb = obs["observation"] if audio else obs
            np.testing.assert_array_equal(rgb, 10 + index)
            if audio:
                assert obs["audio"].any()
                assert obs["audio"].shape == (1260, 4)
                assert obs["audio"].dtype == np.int16
                assert not obs["audio"][:-512].any()
                np.testing.assert_array_equal(obs["audio"][-512::2], -16000)
                np.testing.assert_array_equal(obs["audio"][-511::2], 16000)
        for game in games:
            game.get_state.return_value = None
            game.is_episode_finished.return_value = True
            game.is_episode_timeout_reached.return_value = True
        terminal, _, terminated, truncated, _ = env.step({})
        assert not any(terminated.values())
        assert all(truncated.values())
        assert env.agents == []
        assert set(terminal) == set(env.possible_agents)
        for agent in env.possible_agents:
            assert env.observation_space(agent).contains(terminal[agent])
            before = observations[agent]
            after = terminal[agent]
            before = before if audio else {"observation": before}
            after = after if audio else {"observation": after}
            for key, count in (
                {"observation": 3, "audio": 2} if audio else {"observation": 3}
            ).items():
                assert before[key].any()
                np.testing.assert_array_equal(
                    after[key][..., :count], before[key][..., -count:]
                )
                assert not after[key][..., -count:].any()
        for game in games:
            game.is_episode_finished.return_value = False
            game.is_episode_timeout_reached.return_value = False
        env.agents = env.possible_agents[:]
        monkeypatch.setattr(env, "_restart_agent_worker_process", lambda: None)

        def fail_step(**kwargs):
            if parent_conn.send.call_args.args[0]["cmd"] == "step":
                raise EOFError("worker exited")
            return receive(**kwargs)

        monkeypatch.setattr(env, "_recv_message", fail_step)
        recovered, rewards, terminated, truncated, infos = env.step({})
        assert env.agents == [] and all(truncated.values())
        assert not any(terminated.values()) and not any(rewards.values())
        assert all(env.observation_space(a).contains(o) for a, o in recovered.items())
        for info in infos.values():
            assert info["recovery"] is True
            assert "reset_info" not in info["reset_info"]
        assert env.state_space.contains(env.state())
        values = env.state().values() if audio else [env.state()]
        assert all(not value.any() for value in values)
    finally:
        if coordinator is not None:
            coordinator.close()
        env._parent_conn = None
        env.close()
        env.close()
    for name in names:
        with pytest.raises(FileNotFoundError):
            backend.shared_memory.SharedMemory(name=name)


@pytest.mark.parametrize("failure", ["allocation", "startup"])
def test_audio_shared_memory_is_cleaned_up_on_init_failure(monkeypatch, failure):
    allocated = []
    shared_memory_class = backend.shared_memory.SharedMemory

    def allocate(**kwargs):
        if failure == "allocation" and allocated:
            raise RuntimeError("allocation failed")
        shm = shared_memory_class(**kwargs)
        allocated.append(shm.name)
        return shm

    def spawn(self):
        raise RuntimeError("startup failed")

    monkeypatch.setattr(backend.shared_memory, "SharedMemory", allocate)
    monkeypatch.setattr(
        backend.VizdoomParallelEnv, "_spawn_agent_worker_process", spawn
    )
    with pytest.raises(RuntimeError, match=f"{failure} failed"):
        backend.VizdoomParallelEnv(
            config_file=_CFG,
            resolution="4X3",
            available_buttons=[Button.ATTACK],
            audio_observations=True,
        )
    assert len(allocated) == (1 if failure == "allocation" else 2)
    for name in allocated:
        with pytest.raises(FileNotFoundError):
            shared_memory_class(name=name)


def test_pettingzoo_action_api_selects_space_from_scenario_buttons():
    parameters = inspect.signature(pettingzoo_wrapper.make).parameters
    assert "simple_discrete" not in parameters
    assert "use_multi_binary_action_space" not in parameters


def test_reset_settling_is_mandatory_and_synchronized():
    class FakeGame:
        def __init__(self):
            self.actions = []
            self.advances = []

        def get_available_buttons_size(self):
            return 2

        def set_action(self, action):
            self.actions.append(action)

        def advance_action(self, tics, update_state):
            self.advances.append((tics, update_state))

    class FakeBarrier:
        def __init__(self):
            self.waits = 0

        def wait(self, timeout):
            assert timeout > 0
            self.waits += 1

    game = FakeGame()
    barrier = FakeBarrier()

    _settle_game_after_reset(game, barrier)

    assert game.actions == [[0.0, 0.0]]
    assert len(game.advances) == 35
    assert game.advances[:34] == [(1, False)] * 34
    assert game.advances[-1] == (1, True)
    assert barrier.waits == 35


def test_make_validates_modes_cleans_up_on_wrapper_error_and_supports_custom_wrappers(
    monkeypatch, tmp_path
):
    with pytest.raises(FileNotFoundError):
        pettingzoo_wrapper.make(tmp_path / "missing.cfg")
    with pytest.raises(ValueError, match="timeout must be > 35"):
        base_env_common.VizdoomParallelEnvBase(
            config_file=_CFG,
            available_buttons=[Button.ATTACK],
            timeout=35,
        )

    cfg = tmp_path / "custom.cfg"
    cfg.write_text("available_buttons = { ATTACK }\n", encoding="utf-8")

    closed = []

    class _FakeParallelEnv(ParallelEnv):
        possible_agents = ["agent_0", "agent_1"]
        agents = ["agent_0", "agent_1"]

        def __init__(self, **kwargs):
            self.kwargs = kwargs

        def close(self):
            closed.append(True)

    monkeypatch.setattr(pettingzoo_wrapper, "VizdoomParallelEnv", _FakeParallelEnv)

    def _failing_wrapper(env):
        raise RuntimeError("boom")

    with pytest.raises(RuntimeError, match="boom"):
        pettingzoo_wrapper.make(config_file=str(cfg), wrappers=[_failing_wrapper])
    assert closed == [True]

    tag = []

    def _custom_wrapper(env):
        tag.append("wrapped")
        return env

    env = pettingzoo_wrapper.make(
        config_file=str(cfg),
        wrappers=[_custom_wrapper],
        player_colorsets=(2, 5),
        extra_game_variables=(GameVariable.POSITION_X,),
    )
    assert tag == ["wrapped"]
    assert env.kwargs["player_colorsets"] == (2, 5)
    assert env.kwargs["extra_game_variables"] == (GameVariable.POSITION_X,)


def test_custom_config_probe_and_overrides(tmp_path):
    cfg = tmp_path / "custom.cfg"
    cfg.write_text(
        "available_buttons = { ATTACK }\n"
        "audio_buffer_enabled = true\naudio_buffer_size = 3\n"
        "audio_sampling_rate = SR_11025\n"
        "notifications_buffer_enabled = true\n",
        encoding="utf-8",
    )
    base = base_env_common.VizdoomParallelEnvBase
    env = base(config_file=cfg, skip_frames=7)
    assert env.audio_sampling_rate == 11025
    assert env.notifications_buffer_enabled and env.audio_observations
    assert env.available_buttons == (Button.ATTACK,)
    audio = env.observation_space("agent_0")["audio"]
    assert audio.shape == (int(env.audio_sampling_rate / 35 * 3), 2)
    assert audio.dtype == np.int16
    assert audio.low.min() == -32768 and audio.high.max() == 32767
    disabled = base(config_file=cfg, audio_observations=False)
    assert isinstance(disabled.observation_space("agent_0"), base_env_common.spaces.Box)


@pytest.mark.parametrize("length", [0, 1, 4, 7])
def test_pcm_keeps_latest_stereo_samples(length):
    from vizdoom.pettingzoo_wrapper.core.utils import read_observation

    pcm = np.arange(length * 2, dtype=np.int16).reshape(length, 2) - 3
    state = SimpleNamespace(screen_buffer=None, audio_buffer=pcm)
    audio = read_observation(state, "4X3", audio_samples=4)["audio"]
    expected = np.vstack([np.zeros((4, 2), dtype=np.int16), pcm])[-4:]
    np.testing.assert_array_equal(audio, expected)
    assert audio.dtype == np.int16


def test_capture_audio_window_covers_skip(tmp_path, monkeypatch):
    import runpy
    import sys
    import wave
    from pathlib import Path

    script = (
        Path(__file__).resolve().parents[1]
        / "skills/vizdoom-scenario-design/scripts/capture_multiagent_scenario.py"
    )
    capture = runpy.run_path(str(script))
    cfg = tmp_path / "one.cfg"
    cfg.write_text(
        "audio_buffer_enabled = true\naudio_buffer_size = 1\naudio_sampling_rate = SR_44100\n",
        encoding="utf-8",
    )
    game = vzd.DoomGame()
    try:
        game.load_config(str(cfg))
        assert game.get_audio_buffer_size() == 1
        capture["ensure_audio_window"](game, 4)
        samples = game.get_audio_buffer_size() * game.get_audio_sampling_rate() // 35
        assert samples == 5040
    finally:
        game.close()
    pcm = np.ones((samples, 2), np.int16)
    player = dict(
        idx=0,
        pos=(0, 0),
        angle=0,
        notifications="",
        objects=[],
        audio=pcm,
        audio_rate=44100,
        frames=[{"audio": pcm}] * 3,
    )
    for module in ("PIL", "matplotlib"):
        monkeypatch.setitem(sys.modules, module, None)
    capture["write_exports"](
        tmp_path, dict(scenario="one", wad="one.wad", players=[player], skip=4)
    )
    with wave.open(str(tmp_path / "player0_audio.wav")) as wav:
        assert wav.getnframes() == 3 * 5040 and wav.getnchannels() == 2
