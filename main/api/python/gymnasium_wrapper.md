# Gymnasium Env Wrapper

### *class* VizdoomEnv(config_file: str | None = None, frame_skip: int = 1, max_buttons_pressed: int = 0, render_mode: str | None = None, treat_episode_timeout_as_truncation: bool = True, use_multi_binary_action_space: bool = True, \*\*kwargs: Any)

Base class for Gymnasium interface for ViZDoom.
Child classes are defined in gymnasium_env_defns.py,

* **Parameters:**
  * **config_file** (*Optional* *[**str* *]*) – The path to the config file to load.
    Most settings should be set by this config file.
    If None, all the necessary config must be provided in 

    ```
    **
    ```

    kwargs.
  * **frame_skip** (*int*) – The number of frames the will be advanced per action. 1 = take action on every frame. Default: 1.
  * **max_buttons_pressed** (*int*) – Defines the number of binary buttons that can be selected at once. Default: 1.
    Should be >= 0. If < 0 a RuntimeError is raised.
    If == 0, the binary action space becomes `MultiBinary(len(num_binary_buttons))`
    or `MultiDiscrete([2] * num_binary_buttons)` (depending on `use_multi_binary_action_space` flag)
    and [0, `num_binary_buttons`] number of binary buttons can be selected.
    If > 0, the binary action space becomes `Discrete(n)`
    and `n` actions can be selected.
    `n` is equal to number of possible buttons combinations
    with the number of buttons pressed < `max_buttons_pressed`.
  * **render_mode** (*Optional* *[**str* *]*) – The render mode to use could be either “human” or “rgb_array”
  * **skill_level** (*Optional* *[**int* *]*) – If specified, sets the skill level (difficulty) of the game (overrides config file).
    Valid values are 1 to 5, where 1 is the easiest and 5 is the hardest.
  * **map** (*Optional* *[**str* *]*) – If specified, sets the map to start. Should be a valid map ID defined in the WAD file (overrides config file).
  * **treat_episode_timeout_as_truncation** (*bool*) – If True, the episode will be treated as truncated
    when the internal episode timeout is reached.
    This is compatibility option, ViZDoom versions <1.3.0 behave as if this was set to False.
    Default: True.
  * **use_multi_binary_action_space** (*bool*) – If True, the `MultiBinary(len(num_binary_buttons))` action space
    will be used for buttons binary buttons instead of `MultiDiscrete([2] * len(num_binary_buttons))`.
    This is compatibility option, ViZDoom versions <1.3.0 behave as if this was set to False.
    Default: True.
  * **\*\*kwargs** – Additional config options to set in the DoomGame after loading the config file.

This environment forces the game window to be hidden. Use [`render()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.render) function to see the game.

Observations are dictionaries with different number of entries, depending on if depth/label buffers were
enabled in the config file (CHANNELS == 1 if GRAY8, else 3):

- “screen”: The screen image buffer (always available) as np.ndarray in shape `(HEIGHT, WIDTH, CHANNELS)`.
- “depth”: The depth image as `np.ndarray` in shape `(HEIGHT, WIDTH, 1)`, if enabled by the config file.
- “labels”: The label image buffer as np.ndarray in shape `(HEIGHT, WIDTH, 1)`, if enabled by the config file.
  For info on labels, access env.state.labels variable.
- “automap”: The automap image buffer as `np.ndarray` in shape `(HEIGHT, WIDTH, CHANNELS)`, if enabled by the config file.
- “audio”: The stereo audio buffer as `np.ndarray` in shape `(SAMPLES, 2)`, if enabled.
  `SAMPLES` is the sampling rate divided by 35, multiplied by `audio_buffer_size`.
  The buffer size defaults to `frame_skip` and can be overridden in `**kwargs`.
- “gamevariables”: All game variables, in the order specified by the config file.

Action space can be a single one of binary/continuous action space, or a `Dict` containing both:

- “binary”: Is `Discrete(num_binary_buttons + 1)` if `max_buttons_pressed` >= 1
  or `MultiBinary(len(num_binary_buttons))` if `max_buttons_pressed` == 0 and `use_multi_binary_action_space` is True,
  or `MultiDiscrete([2] * num_binary_buttons)` if `max_buttons_pressed` == 0 and `use_multi_binary_action_space` is False,
- “continuous”: Is `Box(float32.min, float32.max, (num_delta_buttons,), float32)`.

Discrete actions accept Python integers, NumPy integer scalars, and zero-dimensional integer arrays.

#### close()

After the user has finished using the environment, close contains the code necessary to “clean up” the environment.

This is critical for closing rendering windows, database or HTTP connections.
Calling `close` on an already closed environment has no effect and won’t raise an error.

#### render()

Compute the render frames as specified by `render_mode` during the initialization of the environment.

The environment’s `metadata` render modes (env.metadata[“render_modes”]) should contain the possible
ways to implement the render modes. In addition, list versions for most render modes is achieved through
gymnasium.make which automatically applies a wrapper to collect rendered frames.

#### NOTE
As the `render_mode` is known during `__init__`, the objects used to render the environment state
should be initialised in `__init__`.

By convention, if the `render_mode` is:

- None (default): no render is computed.
- “human”: The environment is continuously rendered in the current display or terminal, usually for human consumption.
  This rendering should occur during [`step()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.step) and [`render()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.render) doesn’t need to be called. Returns `None`.
- “rgb_array”: Return a single frame representing the current state of the environment.
  A frame is a `np.ndarray` with shape `(x, y, 3)` representing RGB values for an x-by-y pixel image.
- “ansi”: Return a strings (`str`) or `StringIO.StringIO` containing a terminal-style text representation
  for each time step. The text can include newlines and ANSI escape sequences (e.g. for colors).
- “rgb_array_list” and “ansi_list”: List based version of render modes are possible (except Human) through the
  wrapper, `gymnasium.wrappers.RenderCollection` that is automatically applied during `gymnasium.make(..., render_mode="rgb_array_list")`.
  The frames collected are popped after [`render()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.render) is called or [`reset()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.reset).

#### NOTE
Make sure that your class’s `metadata` `"render_modes"` key includes the list of supported modes.

#### Versionchanged
Changed in version 0.25.0: The render function was changed to no longer accept parameters, rather these parameters should be specified
in the environment initialised, i.e., `gymnasium.make("CartPole-v1", render_mode="human")`

#### reset(\*, seed: int | None = None, options: dict | None = None)

Resets the environment to an initial internal state, returning an initial observation and info.

This method generates a new starting state often with some randomness to ensure that the agent explores the
state space and learns a generalised policy about the environment. This randomness can be controlled
with the `seed` parameter otherwise if the environment already has a random number generator and
[`reset()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.reset) is called with `seed=None`, the RNG is not reset.

Therefore, [`reset()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.reset) should (in the typical use case) be called with a seed right after initialization and then never again.

For Custom environments, the first line of [`reset()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.reset) should be `super().reset(seed=seed)` which implements
the seeding correctly.

#### Versionchanged
Changed in version v0.25: The `return_info` parameter was removed and now info is expected to be returned.

* **Parameters:**
  * **seed** (*optional int*) – The seed that is used to initialize the environment’s PRNG (np_random) and
    the read-only attribute np_random_seed.
    If the environment does not already have a PRNG and `seed=None` (the default option) is passed,
    a seed will be chosen from some source of entropy (e.g. timestamp or /dev/urandom).
    However, if the environment already has a PRNG and `seed=None` is passed, the PRNG will *not* be reset
    and the env’s `np_random_seed` will *not* be altered.
    If you pass an integer, the PRNG will be reset even if it already exists.
    Usually, you want to pass an integer *right after the environment has been initialized and then never again*.
    Please refer to the minimal example above to see this paradigm in action.
  * **options** (*optional dict*) – Additional information to specify how the environment is reset (optional,
    depending on the specific environment)
* **Returns:**
  * **observation** (*ObsType*) – Observation of the initial state. This will be an element of `observation_space`
    (typically a numpy array) and is analogous to the observation returned by [`step()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.step).
  * **info** (*dictionary*) – This dictionary contains auxiliary information complementing `observation`. It should be analogous to
    the `info` returned by [`step()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.step).

#### NOTE
As with [`step()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.step), the returned observation and info must be new data rather than a
buffer that a previous call already returned and that this call has mutated in place.

#### step(action: Any)

Run one timestep of the environment’s dynamics using the agent actions.

When the end of an episode is reached (`terminated or truncated`), it is necessary to call [`reset()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.reset) to
reset this environment’s state for the next episode.

#### Versionchanged
Changed in version 0.26: The Step API was changed removing `done` in favor of `terminated` and `truncated` to make it clearer
to users when the environment had terminated or truncated which is critical for reinforcement learning
bootstrapping algorithms.

* **Parameters:**
  **action** (*ActType*) – an action provided by the agent to update the environment state.
* **Returns:**
  * **observation** (*ObsType*) – An element of the environment’s `observation_space` as the next observation due to the agent actions.
    An example is a numpy array containing the positions and velocities of the pole in CartPole.
  * **reward** (*SupportsFloat*) – The reward as a result of taking the action.
  * **terminated** (*bool*) – Whether the agent reaches the terminal state (as defined under the MDP of the task)
    which can be positive or negative. An example is reaching the goal state or moving into the lava from
    the Sutton and Barto Gridworld. If true, the user needs to call [`reset()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.reset).
  * **truncated** (*bool*) – Whether the truncation condition outside the scope of the MDP is satisfied.
    Typically, this is a timelimit, but could also be used to indicate an agent physically going out of bounds.
    Can be used to end the episode prematurely before a terminal state is reached.
    If true, the user needs to call [`reset()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.reset).
  * **info** (*dict*) – Contains auxiliary diagnostic information (helpful for debugging, learning, and logging).
    This might, for instance, contain: metrics that describe the agent’s performance state, variables that are
    hidden from observations, or individual reward terms that are combined to produce the total reward.
    In OpenAI Gym <v26, it contains “TimeLimit.truncated” to distinguish truncation and termination,
    however this is deprecated in favour of returning terminated and truncated variables.
  * **done** (*bool*) – (Deprecated) A boolean value for if the episode has ended, in which case further [`step()`](#vizdoom.gymnasium_wrapper.base_gymnasium_env.VizdoomEnv.step) calls will
    return undefined results. This was removed in OpenAI Gym v26 in favor of terminated and truncated attributes.
    A done signal may be emitted for different reasons: Maybe the task underlying the environment was solved successfully,
    a certain timelimit was exceeded, or the physics simulation has entered an invalid state.

#### NOTE
Users commonly keep the data from every timestep, most obviously in a replay or rollout buffer, so each
call must return new observation and info objects rather than modifying and returning the same buffer.
`gymnasium.utils.env_checker.check_env()` checks this.
