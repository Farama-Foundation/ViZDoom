"""Shared observation, config-probing, and multiplayer port-reservation utilities."""

from __future__ import annotations

import os
import random
import socket
import tempfile
import time
from contextlib import contextmanager
from dataclasses import dataclass

import numpy as np

import vizdoom as vzd


try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX platforms
    fcntl = None  # type: ignore[assignment]


Observation = np.ndarray | dict[str, np.ndarray]


@dataclass(frozen=True)
class ConfigProbe:
    """Metadata read from a ViZDoom ``.cfg`` file before engine initialization."""

    available_buttons: tuple[vzd.Button, ...]
    audio_buffer_enabled: bool
    audio_sampling_rate: int
    audio_buffer_size: int
    notifications_buffer_enabled: bool
    episode_timeout: int


def concatenate_observations(observations: list[Observation]) -> Observation:
    if isinstance(observations[0], dict):
        return {
            key: np.concatenate([obs[key] for obs in observations], axis=-1)
            for key in observations[0]
        }
    return np.concatenate(observations, axis=-1)


def parse_hw(res: str) -> tuple[int, int]:
    if not isinstance(res, str):
        raise ValueError(f"Invalid resolution: {res!r}")
    parts = res.lower().split("x")
    if len(parts) != 2:
        raise ValueError(f"Invalid resolution: {res!r} (expected '<width>X<height>')")
    try:
        w, h = int(parts[0]), int(parts[1])
    except ValueError as exc:
        raise ValueError(f"Invalid resolution: {res!r}") from exc
    if w <= 0 or h <= 0:
        raise ValueError(f"Resolution dimensions must be positive, got {res!r}")
    return w, h


def get_screen_resolution(resolution: str) -> vzd.ScreenResolution:
    w, h = parse_hw(resolution)
    normalized = f"{w}X{h}"
    try:
        return getattr(vzd.ScreenResolution, f"RES_{normalized}")
    except AttributeError as exc:
        raise ValueError(f"Invalid resolution: {resolution}. Error: {exc}") from exc


def get_live_game_vars(game, available_game_vars) -> dict[str, float]:
    """Return game variables read straight from the engine as flat scalars.

    Works on terminal steps where ``game.get_state()`` returns ``None``.
    """
    return {
        variable.name: float(game.get_game_variable(variable))
        for variable in available_game_vars
    }


def get_privileged_state(game) -> dict:
    """Ground-truth pose and object list from the engine (only when ``privileged_info=True``)."""
    state = game.get_state()
    objects = []
    if state is not None and state.objects is not None:
        for obj in state.objects:
            objects.append(
                {
                    "name": obj.name,
                    "id": int(obj.id),
                    "x": float(obj.position_x),
                    "y": float(obj.position_y),
                    "angle": float(obj.angle),
                }
            )
    return {
        "x": float(game.get_game_variable(vzd.GameVariable.POSITION_X)),
        "y": float(game.get_game_variable(vzd.GameVariable.POSITION_Y)),
        "angle": float(game.get_game_variable(vzd.GameVariable.ANGLE)),
        "health": float(game.get_game_variable(vzd.GameVariable.HEALTH)),
        "objects": objects,
    }


def read_frame(state, resolution) -> np.ndarray:
    if state is not None and state.screen_buffer is not None:
        sb = state.screen_buffer  # planar (C, H, W) from CRCGCB, or (H, W)
        return np.transpose(sb, (1, 2, 0)) if sb.ndim == 3 else sb[..., None]
    w, h = parse_hw(resolution)
    return np.zeros((h, w, 3), dtype=np.uint8)


def read_observation(state, resolution, *, audio_samples: int = 0) -> Observation:
    """Return RGB and optionally the latest stereo PCM window, padded on the left."""
    rgb = read_frame(state, resolution)
    if not audio_samples:
        return rgb
    pcm = np.zeros((audio_samples, 2), dtype=np.int16)
    buffer = None if state is None else state.audio_buffer
    if buffer is not None and buffer.size:
        recent = buffer[-audio_samples:]
        pcm[-len(recent) :] = recent
    return {"observation": rgb, "audio": pcm}


def discover_config(
    config_path: str, *, audio_sampling_rate: vzd.SamplingRate | None = None
) -> ConfigProbe:
    """Inspect a ViZDoom ``.cfg`` file via ``DoomGame.load_config`` without initializing."""
    game = vzd.DoomGame()
    try:
        game.load_config(config_path)
        if audio_sampling_rate is not None:
            game.set_audio_sampling_rate(audio_sampling_rate)
        return ConfigProbe(
            available_buttons=tuple(game.get_available_buttons()),
            audio_buffer_enabled=bool(game.is_audio_buffer_enabled()),
            audio_sampling_rate=game.get_audio_sampling_rate(),
            audio_buffer_size=game.get_audio_buffer_size(),
            notifications_buffer_enabled=game.is_notifications_buffer_enabled(),
            episode_timeout=int(game.get_episode_timeout()),
        )
    finally:
        game.close()


def discover_buttons(config_path: str) -> tuple[vzd.Button, ...]:
    return discover_config(config_path).available_buttons


def is_udp_port_available(host_address: str, port: int) -> bool:
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.bind((host_address, port))
    except OSError:
        return False
    finally:
        sock.close()
    return True


def _port_lock_path(port: int) -> str:
    return os.path.join(tempfile.gettempdir(), f"vizdoom_udp_port_{port}.lock")


def _init_lock_path(slot: int) -> str:
    return os.path.join(tempfile.gettempdir(), f"vizdoom_multi_init_{slot}.lock")


def _require_fcntl() -> None:
    if fcntl is None:
        raise RuntimeError(
            "ViZDoom PettingZoo multiplayer locking requires a POSIX platform with fcntl."
        )


_MIN_UDP_PORT = 1024
_MAX_UDP_PORT = 65535
_MAX_PORT_PROBES = 4096


def _candidate_ports(first: int, floor: int, span: int, increment: int):
    if increment > 1:
        for i in range(span // increment + 1):
            yield floor + (first - floor + i * increment) % span
    for i in range(span):
        yield floor + (first - floor + i) % span


@contextmanager
def reserve_udp_port(
    host_address: str,
    start_port: int,
    increment: int = 1,
    floor_port: int | None = None,
):
    _require_fcntl()
    assert fcntl is not None
    increment = max(1, int(increment))
    floor = _MIN_UDP_PORT if floor_port is None else max(_MIN_UDP_PORT, int(floor_port))
    span = _MAX_UDP_PORT - floor + 1
    if span < 1:
        raise ValueError(f"No usable UDP ports at or above {floor}")
    first = floor + (int(start_port) - floor) % span

    probes = 0
    for port in _candidate_ports(first, floor, span, increment):
        if probes >= _MAX_PORT_PROBES:
            break
        probes += 1
        lock_fd = os.open(_port_lock_path(port), os.O_CREAT | os.O_RDWR, 0o600)
        try:
            try:
                fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                continue

            if is_udp_port_available(host_address, port):
                try:
                    yield port
                finally:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                return
        finally:
            os.close(lock_fd)

    raise RuntimeError(
        f"Could not reserve an available UDP port after {probes} probes "
        f"(hint={start_port}, searched {floor}-{_MAX_UDP_PORT})"
    )


@contextmanager
def reserve_init_slot(max_parallel: int = 20, timeout_sec: float = 10.0):
    if max_parallel <= 1:
        yield None
        return

    _require_fcntl()
    assert fcntl is not None
    deadline = time.time() + timeout_sec
    slot_indices = list(range(int(max_parallel)))
    random.shuffle(slot_indices)

    while time.time() < deadline:
        for slot in slot_indices:
            lock_fd = os.open(_init_lock_path(slot), os.O_CREAT | os.O_RDWR, 0o600)
            try:
                try:
                    fcntl.flock(lock_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    continue

                try:
                    yield slot
                finally:
                    fcntl.flock(lock_fd, fcntl.LOCK_UN)
                return
            finally:
                os.close(lock_fd)

        time.sleep(0.1)

    raise TimeoutError(
        f"Could not acquire a ViZDoom multiplayer init slot within {timeout_sec:.1f}s"
    )
