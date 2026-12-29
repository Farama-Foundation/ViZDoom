"""Stereo audio spectrogram observations for ViZDoom PettingZoo environments.

RGB and stereo STFT are exposed as separate uint8 HWC observations under
``"observation"`` and ``"audio"``, with 3 and 2 channels per stacked frame
respectively.

Audio rows run from 80 Hz to 11025 Hz on a geometric (log-frequency) grid and
columns run oldest to newest across the audio buffer window. Spectrograms are
computed from raw int16 stereo PCM via a 512-sample Hann STFT (128-sample hop)
on a fixed [-60, 0] dBFS magnitude scale mapped to [0, 255] with no per-ear or
per-frame normalization, preserving distance attenuation and interaural level
differences (ILD).
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

import numpy as np
from gymnasium import spaces
from pettingzoo.utils.wrappers import BaseParallelWrapper

import vizdoom as vzd


# Matches vzd.SamplingRate.SR_22050 in ViZDoomGame.cpp
AUDIO_SAMPLE_RATE = 22050

# At 35 tics/s, 8 tics = 5040 stereo samples (game.set_audio_buffer_size(8))
AUDIO_BUFFER_TICS = 8

_FFT_SIZE = 512
_HOP_SIZE = 128
_MIN_FREQUENCY = 80.0
_DB_FLOOR = -60.0
_WINDOW = np.hanning(_FFT_SIZE).astype(np.float32)


def uses_audio_observations(config_path: str) -> bool:
    """Return True if the scenario config enables the ViZDoom audio buffer."""
    path = Path(config_path)
    if not path.is_file():
        return False
    game = vzd.DoomGame()
    try:
        game.load_config(str(path))
        return bool(game.is_audio_buffer_enabled())
    finally:
        game.close()


@lru_cache(maxsize=16)
def _frequency_interpolation(height: int):
    frequencies = np.geomspace(_MIN_FREQUENCY, AUDIO_SAMPLE_RATE / 2, height)
    bins = frequencies * _FFT_SIZE / AUDIO_SAMPLE_RATE
    lower = np.floor(bins).astype(int)
    upper = np.minimum(lower + 1, _FFT_SIZE // 2)
    return lower, upper, (bins - lower)[:, None, None]


def stereo_spectrogram(
    audio_buffer: np.ndarray | None, height: int, width: int
) -> np.ndarray:
    """Return ``(height, width, 2)`` uint8 left/right log-frequency dBFS planes.

    Input is int16 stereo PCM sampled at ``AUDIO_SAMPLE_RATE`` of any length.
    Both ears share a fixed ``[-60, 0]`` dBFS scale without automatic gain control.
    Short buffers are left-padded to one FFT window; wrong shapes are rejected.
    """
    if audio_buffer is None:
        return np.zeros((height, width, 2), dtype=np.uint8)
    audio = np.asarray(audio_buffer)
    if audio.dtype != np.int16 or audio.ndim != 2 or audio.shape[1] != 2:
        raise ValueError(
            "audio_buffer must contain int16 samples in (N, 2) stereo layout"
        )
    if not audio.size or not np.any(audio):
        return np.zeros((height, width, 2), dtype=np.uint8)
    samples = audio.astype(np.float32) / 32768.0
    if len(samples) < _FFT_SIZE:
        samples = np.pad(samples, ((_FFT_SIZE - len(samples), 0), (0, 0)))
    starts = np.arange(0, len(samples) - _FFT_SIZE + 1, _HOP_SIZE)
    if starts[-1] != len(samples) - _FFT_SIZE:
        starts = np.append(starts, len(samples) - _FFT_SIZE)
    windows = samples[starts[:, None] + np.arange(_FFT_SIZE)[None, :]]
    spectrum = np.abs(np.fft.rfft(windows * _WINDOW[None, :, None], axis=1))
    spectrum *= 2.0 / _WINDOW.sum()
    spectrum[:, (0, -1), :] *= 0.5
    magnitude = spectrum.transpose(1, 0, 2)
    lower, upper, weight = _frequency_interpolation(height)
    magnitude = magnitude[lower] * (1 - weight) + magnitude[upper] * weight
    times = np.linspace(starts[0], starts[-1], width)
    positions = np.interp(times, starts, np.arange(len(starts)))
    left = np.floor(positions).astype(int)
    right = np.minimum(left + 1, len(starts) - 1)
    weight = (positions - left)[None, :, None]
    magnitude = magnitude[:, left] * (1 - weight) + magnitude[:, right] * weight
    db = 20 * np.log10(np.maximum(magnitude, 10 ** (_DB_FLOOR / 20)))
    return np.rint(np.clip((db - _DB_FLOOR) / -_DB_FLOOR, 0, 1) * 255).astype(np.uint8)


class AudioSpectrogramWrapper(BaseParallelWrapper):
    """Transform each stereo pair independently, preserving agent and frame order."""

    def __init__(self, env):
        super().__init__(env)
        if not env.audio_observations or env.audio_sampling_rate != AUDIO_SAMPLE_RATE:
            raise ValueError("Spectrograms require 22050 Hz stereo audio")
        self._space = self._convert_space(env.observation_space(env.possible_agents[0]))
        self.state_space = self._convert_space(env.state_space)
        self._audio = {
            agent: np.zeros(self._space["audio"].shape, dtype=np.uint8)
            for agent in env.possible_agents
        }

    @staticmethod
    def _convert_space(space):
        h, w = space["observation"].shape[:2]
        channels = space["audio"].shape[-1]
        return spaces.Dict(
            {
                **space.spaces,
                "audio": spaces.Box(0, 255, shape=(h, w, channels), dtype=np.uint8),
            }
        )

    def observation_space(self, agent):
        return self._space

    def _update(self, observations, *, reset):
        result = {}
        for agent, obs in observations.items():
            h, w = obs["observation"].shape[:2]
            newest = stereo_spectrogram(obs["audio"][:, -2:], h, w)
            history = self._audio[agent]
            if reset:
                history.reshape(h, w, -1, 2)[:] = newest[:, :, None, :]
            else:
                history[..., :-2] = history[..., 2:]
                history[..., -2:] = newest
            result[agent] = {**obs, "audio": history.copy()}
        return result

    def state(self):
        return {
            "observation": np.concatenate(
                [
                    self.env.state_observation(a)["observation"]
                    for a in self.possible_agents
                ],
                axis=-1,
            ),
            "audio": np.concatenate(
                [self._audio[a] for a in self.possible_agents], axis=-1
            ),
        }

    def state_observation(self, agent):
        return {**self.env.state_observation(agent), "audio": self._audio[agent].copy()}

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        return self._update(obs, reset=True), infos

    def step(self, actions):
        obs, rewards, terminated, truncated, infos = self.env.step(actions)
        recovered = any(
            info.get("recovery") or "reset_info" in info for info in infos.values()
        )
        return self._update(obs, reset=recovered), rewards, terminated, truncated, infos
