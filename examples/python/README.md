# Python examples
This directory contains examples of using ViZDoom environment with Python API. They are intended to show how to use different features of the library.


## Gymnasium wrapper examples
The following examples demonstrate how to use the Gymnasium wrapper for ViZDoom.

- [gymnasium_wrapper.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/gymnasium_wrapper.py)
Shows how to use custom ViZDoom environment with [Gymnasium](https://gymnasium.farama.org/).

- [gymnasium_vect_bench.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/gymnasium_vect_bench.py)
Benchmarks Gymnasium vectorized ViZDoom environments for different vectorization modes and number of environments.

- [learning_stable_baselines3.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/learning_stable_baselines3.py)
Contains an example of training PPO agents with stable-baselines3 on ViZDoom Gymnasium environments.


## PettingZoo wrapper examples
The following examples in `multi-agent/` demonstrate how to use the multi-agent PettingZoo `ParallelEnv` wrapper for ViZDoom.

- [multi-agent/pettingzoo_instance.py](multi-agent/pettingzoo_instance.py)
Runs random multi-agent rollouts on any built-in multi-agent scenario or custom `.cfg` file with [PettingZoo](https://pettingzoo.farama.org/).

- [multi-agent/pettingzoo_learning.py](multi-agent/pettingzoo_learning.py)
Minimal pure-PyTorch shared-policy PPO example training multiple agents on ViZDoom PettingZoo environments.

- [multi-agent/pettingzoo_learning_benchmarl.py](multi-agent/pettingzoo_learning_benchmarl.py) and [multi-agent/benchmarl_config.yaml](multi-agent/benchmarl_config.yaml)
Multi-agent RL training example using [BenchMARL](https://github.com/facebookresearch/BenchMARL)'s Hydra workflow (`algorithm=ippo|mappo|...`, or `vdn`/`qmix` on cooperative scenarios) on ViZDoom PettingZoo environments.


## Original ViZDoom API examples
The following examples demonstrate how to use the original ViZDoom API.

- [audio_buffer.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/audio_buffer.py)
Demonstrates how to use the audio buffer.

- [automap_buffer.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/automap_buffer.py)
Demonstrates how to use the automap buffer.

- [basic.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/basic.py)
Demonstrates how to use the most basic features of the environment. It configures the engine, and makes the agent perform random actions. It also prints the current state and the reward earned with every action.

- [buildin_reward_functions.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/buildin_reward_functions.py)
Demonstrates how to set basic built-in rewards from Python API (`set_health_reward`, `set_armor_reward`, `set_item_reward`, `set_kill_reward`, etc).

- [buffers.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/buffers.py)
Demonstrates all the visual buffers (screen buffer, depth buffer, labels buffer, map buffer) available in ViZDoom environment.

- [cig_multiplayer.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/cig_multiplayer.py), [cig_multiplayer_host.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/cig_multiplayer_host.py)
Demonstrates how to configure and play the multiplayer game for CIG competition.

- [cig_multiplayer_bots.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/cig_multiplayer_bots.py)
Demonstrates how to play with bots to simulate the multiplayer game. Helpful for developing an AI agent for CIG competition.

- [cig_singleplayer.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/cig_singleplayer.py), [cig_singleplayer_host.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/cig_singleplayer_host.py)
Demonstrates how to configure and play the singleplayer game for CIG competition.

- [delta_buttons.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/delta_buttons.py)
Shows how delta buttons work (they may take values other than 0 and 1 and can be used for precise movement).

- [fps_test.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/fps_test.py)
Tests the performance of the environment in frames per second. It should give you some idea how fast ViZDoom works on your hardware.

- [labels_buffer.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/labels_buffer.py)
Demonstrates how to use the labels buffer.

- [learning_pytorch.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/learning_pytorch.py)
Contains an example of how to implement basic Q-learning on the interface within PyTorch.

- [learning_tensorflow.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/learning_tensorflow.py)
Contains an example of how to implement basic Q-learning on the interface within Tensorflow.

- [multiple_instances.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/multiple_instances.py), [multiple_instances_advance.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/multiple_instances_advance.py)
Contains examples of how to create a "server" and have multiple agents playing on the server at once.

- [notifications_buffer.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/notifications_buffer.py)
Demonstrates how to enable and read notifications buffer values from game state.

- [objects_and_sectors.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/objects_and_sectors.py)
Demonstrates how to access list of actors/objects and map geometry of the scenario.

- [pyoblige.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/pyoblige.py) (level generator)
Contains an example of how to combine [PyOblige](https://github.com/mwydmuch/PyOblige) with ViZDoom.

- [record_episodes.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/record_episodes.py)
Demonstrates how to record an episode and replay it.

- [record_multiplayer.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/record_multiplayer.py)
Demonstrates how to record the multiplayer game and replay it.

- [save_load_game.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/save_load_game.py)
Demonstrates how to use save and load functionality build into the game engine.

- [scenarios.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/scenarios.py)
Presents different scenarios that come with ViZDoom environment.

- [seed.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/seed.py)
Shows how to run deterministic episodes by setting the seed. After setting the seed every episode will look the same (if the agent behaves deterministically).

- [sectors_visualization.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/sectors_visualization.py)
Renders a one-shot 3D map of sectors (floor/ceiling/walls) and objects, then saves the plot.

- [shaping.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/shaping.py)
Demonstrates how to make use of the game variables to implement [shaping](https://en.wikipedia.org/wiki/Shaping_(psychology)) using health_guided.wad scenario.

- [spectator.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/spectator.py)
Shows how to use the *SPECTATOR* mode in which YOU play Doom and AI is the spectator (intended for apprenticeship learning).

- [test_pytorch.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/test_pytorch.py)
Contains an example of loading a trained PyTorch model and running it in ViZDoom.

- [ticrate.py](https://github.com/mwydmuch/ViZDoom/blob/main/examples/python/ticrate.py)
Demonstrates how to use different ticrates in ASYNC mode.
