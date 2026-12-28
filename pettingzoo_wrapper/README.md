# ViZDoom PettingZoo Wrapper

Lightweight, framework-agnostic [PettingZoo](https://pettingzoo.farama.org/) `ParallelEnv` wrapper for multi-agent ViZDoom scenarios.

Requires only ViZDoom's standard Python runtime dependencies plus `pettingzoo>=1.24.0` (`pip install "vizdoom[pettingzoo]"`). No PyTorch, BenchMARL, TorchRL, W&B, or plotting libraries are imported anywhere in this package.

## Package Layout

Modules are organized into strictly layered subpackages with **one-way dependencies** (enforced automatically by `tests/test_paper_repro.py`):

```text
pettingzoo_wrapper/
├── __init__.py          # Public factory make() and top-level exports
├── scenarios.py         # Immutable SCENARIOS recipe table for shipped scenarios
├── core/                # Engine transport, spaces, and DoomGame configuration
│   ├── base_env.py      # VizdoomParallelEnvBase, configure_doom_game, encode_env_action
│   ├── parallel_env.py  # VizdoomParallelEnv (process-isolated worker + shared memory)
│   └── utils.py         # ConfigProbe / discover_config, frame readers, UDP port locks
├── modalities/          # Non-RGB observation and communication channels
│   ├── audio.py         # Pure-NumPy stereo STFT log-frequency spectrogram
│   ├── vector.py        # VectorObsSpec & VectorStateObservationWrapper
│   └── communication.py # NotificationHistory, token helpers, CommunicationWrapper
└── wrappers/            # Composable PettingZoo BaseParallelWrapper layers
    ├── common.py        # Generic wrappers: SharedRewardWrapper, InternalInfoFilter
    └── rewards.py       # Built-in reward wrappers for shipped multi-agent scenarios
```

Dependency direction (strictly acyclic):

```text
modalities/  <--  core/  <--  wrappers/  <--  scenarios.py  <--  __init__.py
```

- `modalities/` has zero internal dependencies on `core/`, `wrappers/`, or `scenarios.py`.
- `core/` depends only on `modalities/audio.py` (for stereo STFT) and never imports `wrappers/` or `scenarios.py`.
- `wrappers/` never imports `modalities/` or `scenarios.py`.

## Quickstart

### Built-in Scenario

```python
from vizdoom import pettingzoo_wrapper

print(pettingzoo_wrapper.list_scenarios())

env = pettingzoo_wrapper.make(
    scenario="multi_duel",
    num_agents=2,
    resolution="160X120",
    skip_frames=4,
    render_mode="human",
    seed=42,
)
try:
    observations, infos = env.reset(seed=42)
    while env.agents:
        actions = {a: env.action_space(a).sample() for a in env.agents}
        observations, rewards, terminations, truncations, infos = env.step(actions)
        env.render()
finally:
    env.close()
```

### Custom `.cfg` Scenario

```python
import vizdoom as vzd
from pettingzoo.utils.wrappers import BaseParallelWrapper
from vizdoom import pettingzoo_wrapper
from vizdoom.pettingzoo_wrapper import VectorObsSpec


class AliveBonusWrapper(BaseParallelWrapper):
    def step(self, actions):
        obs, rewards, term, trunc, infos = self.env.step(actions)
        for agent, info in infos.items():
            if not info.get("player_dead", False):
                rewards[agent] += 0.01
        return obs, rewards, term, trunc, infos


env = pettingzoo_wrapper.make(
    config_file="/path/to/custom_arena.cfg",
    num_agents=4,
    wrappers=[AliveBonusWrapper],
    vector_obs=VectorObsSpec(keys=("HEALTH", "AMMO2"), scale={"HEALTH": 100.0}),
    player_colorsets=(0, 0, 3, 3),
    extra_game_variables=(vzd.GameVariable.POSITION_X, vzd.GameVariable.POSITION_Y),
    reward_mode="individual",
)
```

## Factory Modes & Wrapper Order

`pettingzoo_wrapper.make(...)` supports three explicit modes:

1. **`scenario="<name>"`**: Builds a shipped scenario from `SCENARIOS` with its default `.cfg`, colorsets, and reward/channel wrapper.
2. **`config_file="/path/to/file.cfg"`**: Builds a raw custom multiplayer environment (no implicit filename matching).
3. **Both `scenario` and `config_file`**: Uses the named scenario's recipe and validation with a custom/held-out `.cfg`.

Wrappers are always applied in this deterministic order:

1. `VizdoomParallelEnv` (`core/parallel_env.py`)
2. Built-in scenario wrapper (when `apply_scenario_wrapper=True`)
3. User `wrappers=[...]` (in the order provided)
4. `SharedRewardWrapper` (when `reward_mode="shared"`)
5. `VectorStateObservationWrapper` (when `vector_obs=True` or a `VectorObsSpec` is passed)
6. `InternalInfoFilter` (strips internal wrapper-plumbing keys from `infos`)

## Episode Lifecycle & Platform Notes

- **Fixed-roster joint episodes**: When any agent terminates or truncates, `step()` returns the final `observations`, `rewards`, `terminations`, `truncations`, and `infos` for all acted agents and clears `env.agents = []`. Subsequent `step()` calls before `reset()` return empty dicts without dispatching IPC.
- **Audio observations**: Auto-detected from `audio_buffer_enabled = true` in the `.cfg` via `DoomGame.load_config` (override explicitly with `audio_observations=True/False`).
- **POSIX requirement**: `VizdoomParallelEnv` uses `fcntl` file locks (UDP port & init-slot reservation) and `multiprocessing` `fork` for zero-copy shared-memory frames.
- **Examples & paper experiments**: See `examples/python/pettingzoo_instance.py` and `examples/python/pettingzoo_learning.py` for lightweight runnable scripts. Full BenchMARL paper reproduction scripts live in `paper_repro/`.
