# ViZDoom PettingZoo wrapper

Install `pip install "vizdoom[pettingzoo]"` on POSIX. The multiplayer backend uses `fork`, shared memory and `fcntl` locks. Each agent controls a networked ViZDoom instance. Choose a multiplayer map and a player count it supports.

```python
from pathlib import Path

import vizdoom as vzd
from vizdoom import pettingzoo_wrapper

env = pettingzoo_wrapper.make(
    config_file=Path(vzd.scenarios_path) / "multi_duel.cfg",
    num_agents=2,
    skip_frames=4,
)
try:
    observations, infos = env.reset(seed=42)
    while env.agents:
        actions = {a: env.action_space(a).sample() for a in env.agents}
        observations, rewards, terminated, truncated, infos = env.step(actions)
finally:
    env.close()
```

- Both `make` and `VizdoomParallelEnv` accept an explicit `config_file` path.
- Relative paths use the working directory.
- To customize the engine rewards or observations, pass `wrappers=[MyWrapper, AnotherWrapper]` to `make`. Each callable wraps the previous environment in order. See the optional `--frag-shaping` example in `examples/python/multi-agent/pettingzoo_instance.py`. Both that script and `examples/python/multi-agent/pettingzoo_learning.py` accept `--config /path/to/map.cfg` (see `examples/python/multi-agent/pettingzoo_learning_benchmarl.py` and `benchmarl_config.yaml` for a BenchMARL + Hydra setup).
  - The PPO example rewards changes in `FRAGCOUNT` for its default packaged duel.
  - An explicit `--config` uses the map rewards unless you add `--frag-shaping`.

## Observations and actions

- RGB observations are HWC uint8 arrays. If audio is enabled the observation is a dictionary with RGB under `observation` and raw stereo PCM under `audio`.
- The config controls audio by default. Override with `audio_observations=True`, `audio_sampling_rate=vzd.SamplingRate.SR_44100` or `audio_buffer_size=4` (tics). The buffer length is independent of `skip_frames`. One frame contains `int(rate_hz / 35 * audio_buffer_size)` samples by two channels, signed int16 from -32768 to 32767. Missing samples are padded with silence on the left.
- With `frame_stack=K`, RGB has shape `(H, W, 3*K)` and PCM has shape `(samples, 2*K)`. Frames run oldest to newest, repeating the first on reset. `state()` concatenates agents on the last axis in `possible_agents` order.
- Binary buttons use a discrete bitmask in config order. Delta buttons or `continuous_actions=True` select a vector with one value per button.
- Each agent's info includes the configured game variables. With `notifications_buffer_enabled=true`, `info["notifications"]` holds raw text snapshots, one on reset and consecutive duplicates collapsed within a step.

## Episode lifecycle

- Reset advances 35 synchronized setup tics. Set a longer episode timeout.
- Every reset and step includes a boolean `recovery` field per agent. It is true when the worker recovered during that call.
- When any player terminates or truncates, the final step includes every acting agent, then `env.agents` becomes empty until reset. If a worker fails during a step and recovers, the environment truncates with zero rewards and returns fresh observations. `info["recovery"]` is true and `info["reset_info"]` contains the new baseline. Stateful wrappers should discard deltas across that boundary. Tensor-based consumers (such as TorchRL's `PettingZooWrapper`) should filter out nested `reset_info` dicts and raw `notifications` string lists after stateful wrappers consume them.
