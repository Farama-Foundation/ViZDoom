"""Process-isolated multi-agent ViZDoom PettingZoo ParallelEnv backend."""

from __future__ import annotations

import multiprocessing as mp
import os
import queue
import random
import threading
import time
from dataclasses import dataclass
from multiprocessing import shared_memory
from multiprocessing.connection import Connection
from pathlib import Path

import numpy as np

import vizdoom as vzd
from vizdoom.pettingzoo_wrapper.core.base_env import (
    DEFAULT_RESPAWN_DELAY,
    RESET_SETTLE_TICS,
    VizdoomParallelEnvBase,
    configure_doom_game,
)
from vizdoom.pettingzoo_wrapper.core.utils import (
    Observation,
    get_live_game_vars,
    get_privileged_state,
    read_observation,
    reserve_init_slot,
    reserve_udp_port,
)


def _get_fork_context():
    try:
        return mp.get_context("fork")
    except ValueError as exc:
        raise RuntimeError(
            "VizdoomParallelEnv requires a POSIX platform supporting multiprocessing 'fork'."
        ) from exc


ctx = _get_fork_context() if "fork" in mp.get_all_start_methods() else None

# Matches +viz_connect_timeout 60
_CONNECT_TIMEOUT = 60.0
_INIT_TIMEOUT = 90.0
_STEP_TIMEOUT = 30.0
_RESET_TIMEOUT = 30.0
_RESET_SETTLE_TICS = RESET_SETTLE_TICS
_HIDDEN_RECOVERY_ATTEMPTS = 1
_INIT_STAGGER_SEC = 0.05
_MAX_INIT_ATTEMPTS = 5
_INIT_SLOT_TIMEOUT = 120.0
_INIT_RETRY_BACKOFF_SEC = 1.0
_INIT_PORT_STRIDE = 20
_PROCESS_INIT_TIMEOUT = (
    _MAX_INIT_ATTEMPTS
    * (_INIT_SLOT_TIMEOUT + _INIT_TIMEOUT + _CONNECT_TIMEOUT + _INIT_RETRY_BACKOFF_SEC)
    + 30.0
)


def _settle_game_after_reset(game, step_barrier) -> None:
    """Advance synchronized ACS setup tics without exposing them as policy steps."""
    noop = [0.0] * game.get_available_buttons_size()
    game.set_action(noop)
    for tic in range(_RESET_SETTLE_TICS):
        game.advance_action(1, tic == _RESET_SETTLE_TICS - 1)
        step_barrier.wait(timeout=_STEP_TIMEOUT)


def _max_parallel_init(num_agents: int) -> int:
    try:
        cpus = len(os.sched_getaffinity(0))
    except AttributeError:
        cpus = os.cpu_count() or 1
    return max(1, cpus // max(1, int(num_agents)))


# Info key holding engine ground truth when privileged_info=True.
PRIVILEGED_INFO_KEY = "privileged"


@dataclass(frozen=True)
class _Task:
    cmd: str
    action: list[float] | None = None
    port: int | None = None
    tics: int = 1
    command: str | None = None


class _AgentWorkerCrashed(RuntimeError):
    pass


# Serializes SharedMemory creation and fork() against resource_tracker locks.
_FORK_LOCK = threading.Lock()


def _agent_worker_thread(  # noqa: C901
    *,
    task_queue: queue.Queue[_Task],
    result_queue: queue.Queue[dict],
    step_barrier: threading.Barrier,
    frame_out: Observation,
    config_path: str,
    resolution: str,
    timeout: int | None,
    num_agents: int,
    agent_id: int,
    is_host: bool,
    host_address: str,
    async_mode: bool,
    netmode: int,
    ticrate: int,
    seed: int | None,
    verbose: bool,
    available_buttons: tuple[vzd.Button, ...],
    privileged_info: bool = False,
    audio_observations: bool = False,
    audio_sampling_rate: vzd.SamplingRate | None = None,
    audio_buffer_size: int | None = None,
    player_colorsets: tuple[int, ...] | None = None,
    respawn_delay: int = DEFAULT_RESPAWN_DELAY,
    extra_game_variables: tuple[vzd.GameVariable, ...] = (),
) -> None:
    game = None
    available_game_vars = []
    frames_advanced = 0
    audio_samples = frame_out["audio"].shape[0] if isinstance(frame_out, dict) else 0
    notifications = False

    def _write_frame(state) -> None:
        observation = read_observation(state, resolution, audio_samples=audio_samples)
        if isinstance(frame_out, dict):
            for key, buffer in frame_out.items():
                buffer[...] = observation[key]
        else:
            frame_out[...] = observation

    def _close_game() -> None:
        nonlocal game
        if game is not None:
            try:
                game.close()
            except Exception:
                pass
            game = None

    try:
        while True:
            task = task_queue.get()
            if task.cmd == "close":
                break

            try:
                if task.cmd == "init":
                    _close_game()
                    if task.port is None:
                        raise ValueError("init task requires a port")
                    game = configure_doom_game(
                        config_path=config_path,
                        resolution=resolution,
                        ticrate=ticrate,
                        async_mode=async_mode,
                        timeout=timeout,
                        seed=seed,
                        is_host=is_host,
                        num_agents=num_agents,
                        host_address=host_address,
                        port=int(task.port),
                        netmode=netmode,
                        agent_idx=agent_id,
                        available_buttons=available_buttons,
                        privileged_info=privileged_info,
                        audio_observations=audio_observations,
                        audio_sampling_rate=audio_sampling_rate,
                        audio_buffer_size=audio_buffer_size,
                        player_colorsets=player_colorsets,
                        respawn_delay=respawn_delay,
                        extra_game_variables=extra_game_variables,
                    )
                    if not is_host:
                        time.sleep(0.5 + random.uniform(0.5, 1.0))
                    notifications = game.is_notifications_buffer_enabled()
                    game.init()
                    available_game_vars = game.get_available_game_variables()
                    frames_advanced = 0
                    result_queue.put({"status": "ready"})
                    continue

                if game is None:
                    raise RuntimeError(
                        f"Agent {agent_id} received {task.cmd} before init"
                    )

                if task.cmd == "reset":
                    game.new_episode()
                    _settle_game_after_reset(game, step_barrier)
                    if game.is_episode_finished():
                        raise RuntimeError(
                            f"Agent {agent_id} episode already finished during reset settling "
                            "(check episode_timeout > 35 tics)"
                        )
                    state = game.get_state()
                    info = {
                        "num_frames": 1,
                        "player_dead": bool(game.is_player_dead()),
                        "just_died": False,
                        "step": 0,
                    }
                    info.update(get_live_game_vars(game, available_game_vars))
                    if notifications:
                        info["notifications"] = [
                            state.notifications_buffer if state is not None else ""
                        ]
                    if privileged_info:
                        info[PRIVILEGED_INFO_KEY] = get_privileged_state(game)
                    frames_advanced = 0
                    _write_frame(state)
                    result_queue.put(
                        {
                            "reward": 0.0,
                            "terminated": False,
                            "truncated": False,
                            "info": info,
                        }
                    )
                    continue

                if task.cmd == "command":
                    game.send_game_command(str(task.command))
                    result_queue.put({"status": "ok"})
                    continue

                if task.cmd != "step":
                    raise ValueError(f"Unknown task {task.cmd}")

                action = task.action if task.action is not None else []
                tics = max(1, int(task.tics))
                was_dead_before = game.is_player_dead()
                died_during_step = False
                game.set_action(action)
                snapshots: list[str] = []
                executed_tics = 0
                step_reward = 0.0
                finished = bool(game.is_episode_finished())

                for tic in range(tics):
                    update_state = tic == tics - 1
                    if not finished:
                        game.advance_action(1, update_state or notifications)
                        executed_tics += 1
                        if game.is_player_dead():
                            died_during_step = True
                        finished = bool(game.is_episode_finished())
                        if notifications:
                            step_reward += float(game.get_last_reward())
                            text_state = game.get_state()
                            snapshot = (
                                text_state.notifications_buffer
                                if text_state is not None
                                else ""
                            )
                            if not snapshots or snapshot != snapshots[-1]:
                                snapshots.append(snapshot)
                        elif update_state or finished:
                            step_reward = float(game.get_last_reward())
                    if not update_state:
                        # Keep all synchronous multiplayer peers aligned across every tic barrier.
                        step_barrier.wait(timeout=_STEP_TIMEOUT)

                is_dead = game.is_player_dead()
                just_died = died_during_step and not was_dead_before
                episode_finished = bool(game.is_episode_finished())
                truncated = episode_finished and bool(game.is_episode_timeout_reached())
                terminated = episode_finished and not truncated
                frames_advanced += executed_tics
                state = game.get_state()
                info = {
                    "num_frames": executed_tics,
                    "player_dead": is_dead,
                    "just_died": just_died,
                    "step": frames_advanced,
                }
                info.update(get_live_game_vars(game, available_game_vars))
                if notifications:
                    info["notifications"] = snapshots
                if privileged_info:
                    info[PRIVILEGED_INFO_KEY] = get_privileged_state(game)
                _write_frame(state)
                result_queue.put(
                    {
                        "reward": step_reward,
                        "terminated": terminated,
                        "truncated": truncated,
                        "info": info,
                    }
                )
            except Exception as exc:
                result_queue.put(
                    {"status": "crashed", "error": f"{type(exc).__name__}: {exc}"}
                )
                break
    finally:
        _close_game()


class _AgentWorkerCoordinator:
    def __init__(
        self,
        *,
        config_path: str,
        resolution: str,
        timeout: int | None,
        skip_frames: int,
        num_agents: int,
        host_address: str,
        port: int,
        slot_index: int,
        async_mode: bool,
        netmode: int,
        ticrate: int,
        seed: int | None,
        verbose: bool,
        available_buttons: tuple[vzd.Button, ...],
        frames: Observation,
        privileged_info: bool = False,
        audio_observations: bool = False,
        audio_sampling_rate: vzd.SamplingRate | None = None,
        audio_buffer_size: int | None = None,
        player_colorsets: tuple[int, ...] | None = None,
        respawn_delay: int = DEFAULT_RESPAWN_DELAY,
        extra_game_variables: tuple[vzd.GameVariable, ...] = (),
    ) -> None:
        self.config_path = config_path
        self.resolution = resolution
        self.timeout = timeout
        self.skip_frames = max(1, int(skip_frames))
        self.num_agents = int(num_agents)
        self.host_address = host_address
        self.base_port = int(port)
        self.slot_index = int(slot_index)
        self.async_mode = bool(async_mode)
        self.netmode = int(netmode)
        self.ticrate = int(ticrate)
        self.seed = seed
        self.verbose = bool(verbose)
        self.available_buttons = available_buttons
        self.privileged_info = bool(privileged_info)
        self.audio_observations = bool(audio_observations)
        self.audio_sampling_rate = audio_sampling_rate
        self.audio_buffer_size = audio_buffer_size
        self.player_colorsets = player_colorsets
        self.respawn_delay = int(respawn_delay)
        self.extra_game_variables = tuple(extra_game_variables)
        self._shm_frames = frames
        self._agent_worker_task_queues: list[queue.Queue[_Task]] = []
        self._agent_worker_result_queues: list[queue.Queue[dict]] = []
        self._agent_worker_threads: list[threading.Thread] = []
        self._step_barrier: threading.Barrier | None = None
        self._port = self.base_port
        self._init_attempts = 0
        self._initialize_agent_workers()

    def _close_agent_worker_threads(self, join_timeout: float = 1.0) -> None:
        if self._step_barrier is not None:
            self._step_barrier.abort()
        for task_queue in self._agent_worker_task_queues:
            try:
                task_queue.put(_Task("close"))
            except Exception:
                pass
        for thread in self._agent_worker_threads:
            thread.join(timeout=join_timeout)
        self._agent_worker_task_queues.clear()
        self._agent_worker_result_queues.clear()
        self._agent_worker_threads.clear()
        self._step_barrier = None

    def _spawn_agent_worker_threads(self) -> None:
        self._step_barrier = threading.Barrier(self.num_agents)
        for agent_id in range(self.num_agents):
            task_queue: queue.Queue[_Task] = queue.Queue()
            result_queue: queue.Queue[dict] = queue.Queue()
            thread = threading.Thread(
                target=_agent_worker_thread,
                kwargs=dict(
                    task_queue=task_queue,
                    result_queue=result_queue,
                    step_barrier=self._step_barrier,
                    frame_out=(
                        {
                            key: frames[agent_id]
                            for key, frames in self._shm_frames.items()
                        }
                        if isinstance(self._shm_frames, dict)
                        else self._shm_frames[agent_id]
                    ),
                    config_path=self.config_path,
                    resolution=self.resolution,
                    timeout=self.timeout,
                    num_agents=self.num_agents,
                    agent_id=agent_id,
                    is_host=(agent_id == 0),
                    host_address=self.host_address,
                    async_mode=self.async_mode,
                    netmode=self.netmode,
                    ticrate=self.ticrate,
                    seed=(None if self.seed is None else int(self.seed) + agent_id),
                    verbose=self.verbose,
                    available_buttons=self.available_buttons,
                    privileged_info=self.privileged_info,
                    audio_observations=self.audio_observations,
                    audio_sampling_rate=self.audio_sampling_rate,
                    audio_buffer_size=self.audio_buffer_size,
                    player_colorsets=self.player_colorsets,
                    respawn_delay=self.respawn_delay,
                    extra_game_variables=self.extra_game_variables,
                ),
                daemon=True,
            )
            thread.start()
            self._agent_worker_task_queues.append(task_queue)
            self._agent_worker_result_queues.append(result_queue)
            self._agent_worker_threads.append(thread)

    def _initialize_agent_workers(self) -> None:
        last_error: Exception | None = None
        max_parallel = _max_parallel_init(self.num_agents)
        for init_attempt in range(1, _MAX_INIT_ATTEMPTS + 1):
            self._close_agent_worker_threads()
            self._spawn_agent_worker_threads()
            requested_port = self.base_port + (init_attempt - 1) * _INIT_PORT_STRIDE
            try:
                with reserve_init_slot(
                    max_parallel=max_parallel, timeout_sec=_INIT_SLOT_TIMEOUT
                ):
                    with reserve_udp_port(
                        self.host_address,
                        requested_port,
                        increment=_INIT_PORT_STRIDE,
                    ) as port:
                        self._port = int(port)
                        for agent_id, task_queue in enumerate(
                            self._agent_worker_task_queues
                        ):
                            task_queue.put(_Task("init", port=self._port))
                            if agent_id + 1 < self.num_agents:
                                time.sleep(_INIT_STAGGER_SEC)
                        self._await_startup()
                self._init_attempts = init_attempt
                return
            except Exception as exc:
                last_error = exc
                self._close_agent_worker_threads(join_timeout=_CONNECT_TIMEOUT + 5.0)
                if init_attempt < _MAX_INIT_ATTEMPTS:
                    time.sleep(min(_INIT_RETRY_BACKOFF_SEC, 0.2 * init_attempt))
        raise RuntimeError(
            "Failed to initialize ViZDoom multiplayer agent workers after retries "
            f"(slot={self.slot_index}, seed={self.seed}, base_port={self.base_port}): {last_error}"
        )

    def _await_startup(self) -> None:
        deadline = time.time() + _INIT_TIMEOUT
        for agent_id, result_queue in enumerate(self._agent_worker_result_queues):
            timeout = max(0.1, deadline - time.time())
            try:
                result = result_queue.get(timeout=timeout)
            except queue.Empty as exc:
                raise TimeoutError(
                    f"Agent {agent_id} init timeout after {_INIT_TIMEOUT:.1f}s"
                ) from exc
            if result.get("status") == "ready":
                continue
            raise RuntimeError(
                f"Agent {agent_id} init failed: {result.get('error', 'unknown error')}"
            )

    def _dispatch(self, tasks: list[_Task], timeout: float) -> list[dict]:
        for task_queue, task in zip(self._agent_worker_task_queues, tasks):
            task_queue.put(task)

        results: list[dict] = []
        deadline = time.time() + timeout
        for agent_id, result_queue in enumerate(self._agent_worker_result_queues):
            remaining = max(0.1, deadline - time.time())
            try:
                result = result_queue.get(timeout=remaining)
            except queue.Empty as exc:
                raise TimeoutError(
                    f"Agent {agent_id} {tasks[agent_id].cmd} timeout after {timeout:.1f}s"
                ) from exc
            if isinstance(result, dict) and result.get("status") == "crashed":
                raise _AgentWorkerCrashed(
                    result.get("error", f"agent {agent_id} crashed")
                )
            results.append(result)
        return results

    def reset(self) -> dict:
        tasks = [_Task("reset") for _ in range(self.num_agents)]
        results = self._dispatch(tasks, _RESET_TIMEOUT)
        infos = {
            f"agent_{agent_id}": result["info"]
            for agent_id, result in enumerate(results)
        }
        return {"infos": infos}

    def step(self, actions: list[list[float]]) -> dict:
        results = self._dispatch(
            [_Task("step", action=action, tics=self.skip_frames) for action in actions],
            _STEP_TIMEOUT,
        )
        rewards = {}
        terminations = {}
        truncations = {}
        infos = {}

        for agent_id, result in enumerate(results):
            agent_name = f"agent_{agent_id}"
            rewards[agent_name] = float(result["reward"])
            terminations[agent_name] = bool(result.get("terminated", False))
            truncations[agent_name] = bool(result.get("truncated", False))
            infos[agent_name] = result["info"]

        return {
            "rewards": rewards,
            "terminations": terminations,
            "truncations": truncations,
            "infos": infos,
        }

    def send_game_command(self, command: str, agent_id: int = 0) -> dict:
        """Run a console command in one agent's game."""
        if not 0 <= int(agent_id) < self.num_agents:
            raise ValueError(f"agent_id {agent_id} out of range")
        self._agent_worker_task_queues[int(agent_id)].put(
            _Task("command", command=str(command))
        )
        result_queue = self._agent_worker_result_queues[int(agent_id)]
        try:
            result = result_queue.get(timeout=_STEP_TIMEOUT)
        except queue.Empty as exc:
            raise TimeoutError(
                f"Agent {agent_id} command timeout after {_STEP_TIMEOUT:.1f}s"
            ) from exc
        if isinstance(result, dict) and result.get("status") == "crashed":
            raise _AgentWorkerCrashed(result.get("error", f"agent {agent_id} crashed"))
        return {}

    def debug_status(self) -> dict:
        return {
            "slot_index": self.slot_index,
            "seed": self.seed,
            "base_port": self.base_port,
            "port": self._port,
            "init_attempts": self._init_attempts,
        }

    def close(self) -> None:
        self._close_agent_worker_threads()


def _agent_worker_process_main(conn: Connection, kwargs: dict) -> None:
    coordinator = None
    try:
        coordinator = _AgentWorkerCoordinator(**kwargs)
        conn.send({"status": "ready", **coordinator.debug_status()})
        while True:
            try:
                message = conn.recv()
            except EOFError:
                break
            cmd = message.get("cmd")
            if cmd == "close":
                conn.send({"status": "closed"})
                break
            if cmd == "reset":
                conn.send({"status": "ok", **coordinator.reset()})
                continue
            if cmd == "step":
                conn.send({"status": "ok", **coordinator.step(message["actions"])})
                continue
            if cmd == "command":
                conn.send(
                    {
                        "status": "ok",
                        **coordinator.send_game_command(
                            message["command"], int(message.get("agent_id", 0))
                        ),
                    }
                )
                continue
            raise ValueError(f"Unknown parent command: {cmd}")
    except Exception as exc:
        try:
            conn.send({"status": "error", "error": f"{type(exc).__name__}: {exc}"})
        except Exception:
            pass
    finally:
        if coordinator is not None:
            coordinator.close()
        try:
            conn.close()
        except Exception:
            pass


class VizdoomParallelEnv(VizdoomParallelEnvBase):
    """PettingZoo ``ParallelEnv`` backed by networked ViZDoom instances in a worker process.

    Uses a fixed-roster joint episode lifecycle: once any agent terminates or truncates,
    the step returns observations, rewards, flags, and infos for all agents that acted,
    and ``self.agents`` becomes ``[]`` until the next ``reset()``.
    """

    def __init__(self, config_file: str | Path, **kwargs) -> None:
        barrier_timeout = kwargs.pop("barrier_timeout", _STEP_TIMEOUT)
        self._barrier_timeout = (
            _STEP_TIMEOUT if barrier_timeout is None else float(barrier_timeout)
        )
        self._daemon = bool(kwargs.get("daemon", True))
        self._slot_index = int(kwargs.pop("slot_index", 0))
        super().__init__(config_file=config_file, **kwargs)
        self._shm_obs_shape = (self._num_agents, *self._raw_obs_shape)
        self._shms: dict[str, shared_memory.SharedMemory] = {}
        self._parent_conn: Connection | None = None
        self._process = None
        self._pending_reset_infos: dict[str, dict] | None = None
        self._pending_hidden_reset = False
        self._current_agent_worker_port = int(self.port)
        self._last_init_attempts = 0
        self._last_recovery_phase = "none"
        self._recovery_count = 0
        try:
            shapes = {"observation": self._shm_obs_shape}
            if self.audio_observations:
                shapes["audio"] = (self._num_agents, *self._raw_audio_shape)
            frames = {}
            for key, shape in shapes.items():
                dtype = np.dtype(np.int16 if key == "audio" else np.uint8)
                with _FORK_LOCK:
                    shm = shared_memory.SharedMemory(
                        create=True, size=int(np.prod(shape)) * dtype.itemsize
                    )
                self._shms[key] = shm
                frames[key] = np.ndarray(shape, dtype=dtype, buffer=shm.buf)
            self._shm_frames = (
                frames if self.audio_observations else frames["observation"]
            )
            self._spawn_agent_worker_process()
        except Exception:
            self.close()
            raise

    def _spawn_agent_worker_process(self) -> None:
        fork_ctx = _get_fork_context() if ctx is None else ctx
        parent_conn, child_conn = fork_ctx.Pipe(duplex=True)
        process = fork_ctx.Process(
            target=_agent_worker_process_main,
            kwargs=dict(
                conn=child_conn,
                kwargs=dict(
                    config_path=self.config_file,
                    resolution=self.resolution,
                    timeout=self._timeout,
                    skip_frames=self._skip_frames,
                    num_agents=self._num_agents,
                    host_address=self.host_address,
                    port=self.port,
                    slot_index=self._slot_index,
                    async_mode=self.async_mode,
                    netmode=self.netmode,
                    ticrate=self.ticrate,
                    seed=self._ext_seed,
                    verbose=self.verbose,
                    available_buttons=self.available_buttons,
                    privileged_info=self.privileged_info,
                    audio_observations=self.audio_observations,
                    audio_sampling_rate=self._sampling_rate_override,
                    audio_buffer_size=self.audio_buffer_size,
                    player_colorsets=self.player_colorsets,
                    respawn_delay=self.respawn_delay,
                    extra_game_variables=self.extra_game_variables,
                    frames=self._shm_frames,
                ),
            ),
            daemon=self._daemon,
        )
        with _FORK_LOCK:
            process.start()
        child_conn.close()
        self._parent_conn = parent_conn
        self._process = process
        try:
            message = self._recv_message(timeout=_PROCESS_INIT_TIMEOUT)
        except BaseException:
            self._shutdown_agent_worker_process()
            raise
        self._current_agent_worker_port = int(message.get("port", self.port))
        self._last_init_attempts = int(message.get("init_attempts", 0))

    def _recv_message(self, timeout: float) -> dict:
        if self._parent_conn is None:
            raise RuntimeError("Agent worker process is not available")
        deadline = time.time() + timeout
        while True:
            remaining = deadline - time.time()
            if remaining <= 0.0:
                exitcode = None if self._process is None else self._process.exitcode
                raise TimeoutError(
                    f"Agent worker process timeout after {timeout:.1f}s (exitcode={exitcode})"
                )
            if self._parent_conn.poll(min(1.0, remaining)):
                break
            if self._process is not None and self._process.exitcode is not None:
                raise RuntimeError(f"Child worker died ({self._process.exitcode})")
        try:
            message = self._parent_conn.recv()
        except EOFError as exc:
            raise RuntimeError("Worker closed pipe") from exc
        status = message.get("status")
        if status in {"ready", "ok", "closed"}:
            return message
        raise RuntimeError(message.get("error", "agent worker process failed"))

    def _shutdown_agent_worker_process(self) -> None:
        if self._parent_conn is not None:
            try:
                self._parent_conn.send({"cmd": "close"})
                if self._parent_conn.poll(timeout=1.0):
                    self._parent_conn.recv()
            except Exception:
                pass
            try:
                self._parent_conn.close()
            except Exception:
                pass
            self._parent_conn = None

        if self._process is not None:
            self._process.join(timeout=1.0)
            if self._process.is_alive():
                self._process.terminate()
                self._process.join(timeout=1.0)
            if self._process.is_alive():
                self._process.kill()
                self._process.join(timeout=1.0)
            self._process = None

    def _restart_agent_worker_process(self) -> None:
        self._shutdown_agent_worker_process()
        self._spawn_agent_worker_process()

    def _read_shm_observations(self) -> dict[str, Observation]:
        if isinstance(self._shm_frames, dict):
            return {
                agent: {
                    key: frames[agent_id].copy()
                    for key, frames in self._shm_frames.items()
                }
                for agent_id, agent in enumerate(self.possible_agents)
            }
        return {
            agent: self._shm_frames[agent_id].copy()
            for agent_id, agent in enumerate(self.possible_agents)
        }

    def _hidden_reset_after_recovery(
        self,
    ) -> tuple[dict[str, Observation], dict[str, dict]]:
        assert self._parent_conn is not None
        self._parent_conn.send({"cmd": "reset"})
        message = self._recv_message(timeout=_RESET_TIMEOUT)
        obs = self._stack_observations(self._read_shm_observations(), reset=True)
        infos = message["infos"]
        self.agents = self.possible_agents[:]
        self._pending_reset_infos = {
            agent: info.copy() for agent, info in infos.items()
        }
        self._pending_hidden_reset = True
        return obs, infos

    def _attach_pending_reset_infos(self, infos: dict[str, dict]) -> None:
        if self._pending_reset_infos is None or not self._pending_hidden_reset:
            for info in infos.values():
                info.setdefault("recovery", False)
            return

        pending_reset_infos = self._pending_reset_infos
        self._pending_reset_infos = None
        self._pending_hidden_reset = False

        for agent_name, info in infos.items():
            if not isinstance(info, dict):
                continue
            info["recovery"] = True
            reset_info = pending_reset_infos.get(agent_name)
            if reset_info is not None and "reset_info" not in info:
                info["reset_info"] = reset_info

    def _recover_after_error(
        self, phase: str, exc: BaseException
    ) -> tuple[dict[str, Observation], dict[str, dict]]:
        self._last_recovery_phase = phase
        self._recovery_count += 1
        print(
            f"hidden recovery #{self._recovery_count} slot={self._slot_index} "
            f"phase={phase} base_port={self.port} "
            f"current_port={self._current_agent_worker_port} "
            f"error={type(exc).__name__}: {exc}",
            flush=True,
        )
        self._restart_agent_worker_process()
        obs, infos = self._hidden_reset_after_recovery()
        if self.verbose:
            print(
                f"hidden recovery success slot={self._slot_index} phase={phase} "
                f"base_port={self.port} current_port={self._current_agent_worker_port}",
                flush=True,
            )
        return obs, infos

    def _format_backend_failure(self, phase: str, exc: BaseException) -> RuntimeError:
        return RuntimeError(
            f"ViZDoom PettingZoo backend {phase} failed "
            f"(slot={self._slot_index}, base_port={self.port}, current_port={self._current_agent_worker_port}, "
            f"init_attempts={self._last_init_attempts}): {type(exc).__name__}: {exc}"
        )

    def reset(self, seed=None, options=None):
        if seed is not None and (
            self._ext_seed is None or int(seed) != int(self._ext_seed)
        ):
            self._ext_seed = int(seed)
            self._restart_agent_worker_process()

        def _do_reset(*, recovered=False):
            assert self._parent_conn is not None
            self._parent_conn.send({"cmd": "reset"})
            message = self._recv_message(timeout=_RESET_TIMEOUT)
            obs = self._stack_observations(self._read_shm_observations(), reset=True)
            infos = message["infos"]
            for info in infos.values():
                info["recovery"] = recovered
            self.agents = self.possible_agents[:]
            self._pending_reset_infos = None
            self._pending_hidden_reset = False
            return obs, infos

        try:
            return _do_reset()
        except Exception as exc:
            first_error = exc
            if _HIDDEN_RECOVERY_ATTEMPTS < 1:
                raise self._format_backend_failure(
                    "reset", first_error
                ) from first_error
            try:
                self._recover_after_error("reset", first_error)
                return _do_reset(recovered=True)
            except Exception as retry_exc:
                raise self._format_backend_failure("reset", retry_exc) from first_error

    def step(self, actions):
        if not self.agents:
            return {}, {}, {}, {}, {}

        flat_actions: list[list[float]] = []
        for agent in self.possible_agents:
            agent_action = actions.get(agent, self._noop_action())
            encoded = self._encode_env_action(agent_action)
            if len(encoded) != self._act_len:
                raise ValueError(
                    f"Encoded action length {len(encoded)} != expected {self._act_len}"
                )
            flat_actions.append(encoded)

        def _do_step():
            assert self._parent_conn is not None
            self._parent_conn.send({"cmd": "step", "actions": flat_actions})
            message = self._recv_message(timeout=self._barrier_timeout)
            observations = self._stack_observations(
                self._read_shm_observations(), reset=False
            )
            rewards = message["rewards"]
            terminations = message["terminations"]
            truncations = message["truncations"]
            infos = message["infos"]
            self._attach_pending_reset_infos(infos)

            # Fixed-roster joint episode completion: retire all agents together.
            if any(terminations.values()):
                for agent in self.possible_agents:
                    terminations[agent] = True
                    truncations[agent] = False
                self.agents = []
            elif any(truncations.values()):
                for agent in self.possible_agents:
                    truncations[agent] = True
                self.agents = []
            return observations, rewards, terminations, truncations, infos

        try:
            return _do_step()
        except Exception as exc:
            first_error = exc
            if _HIDDEN_RECOVERY_ATTEMPTS < 1:
                raise self._format_backend_failure("step", first_error) from first_error
            try:
                observations, infos = self._recover_after_error("step", first_error)
                self._attach_pending_reset_infos(infos)
                rewards = dict.fromkeys(self.possible_agents, 0.0)
                terminations = dict.fromkeys(self.possible_agents, False)
                truncations = dict.fromkeys(self.possible_agents, True)
                self.agents = []
                return observations, rewards, terminations, truncations, infos
            except Exception as retry_exc:
                raise self._format_backend_failure("step", retry_exc) from first_error

    def send_game_command(self, command: str, agent_id: int = 0) -> None:
        """Send a ViZDoom console command through one agent's game."""
        assert self._parent_conn is not None
        self._parent_conn.send(
            {"cmd": "command", "command": str(command), "agent_id": int(agent_id)}
        )
        self._recv_message(timeout=self._barrier_timeout)

    def close(self) -> None:
        self._shutdown_agent_worker_process()
        self._shm_frames = {}
        for shm in self._shms.values():
            try:
                shm.close()
            except Exception:
                pass
            try:
                shm.unlink()
            except Exception:
                pass
        self._shms.clear()

    def debug_status(self) -> dict[str, int | str]:
        return {
            "slot_index": self._slot_index,
            "base_port": int(self.port),
            "current_port": int(self._current_agent_worker_port),
            "seed": -1 if self._ext_seed is None else int(self._ext_seed),
            "init_attempts": int(self._last_init_attempts),
            "hidden_reset_pending": bool(self._pending_hidden_reset),
            "last_recovery_phase": self._last_recovery_phase,
            "recovery_count": int(self._recovery_count),
        }
