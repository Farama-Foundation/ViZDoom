---
hide-toc: true
firstpage:
lastpage:
---

```{project-logo} _static/img/vizdoom-text-transparent.png
:alt: ViZDoom Logo
:class: farama-black-logo-invert
```

```{project-heading}
Train and evaluate agents that play Doom using visual observations.
```

```{figure} _static/img/vizdoom-demo.gif
   :alt: ViZDoom Demo
```

This library lets you create environments based on the Doom engine. It is primarily intended for research in machine visual learning and deep reinforcement learning, in particular. The library is written in C++ and provides a Python API and wrappers for Gymnasium/OpenAI Gym interface. It is multi-platform (Linux, macOS, Windows), lightweight (just a few MB), and fast (capable of rendering even 7000 fps on a single CPU thread). The design of the library is meant to give high customization options; it supports single-player as well as multi-player modes and implements many additional features like access to the depth buffer (3D vision), automatic labeling of game objects visible in the frame, access to the audio buffer, access to the list of actors/objects and map geometry, off-screen rendering, episode recording, in-game time scaling. While it provides a set of simple exemplary scenarios, it easily allows one to create custom ones thanks to the visual editors and scripting language supported by the engine. ViZDoom is based on [ZDoom](https://zdoom.org) source-port to provide the game mechanics.


Use Gymnasium to initialize and interact with the default ViZDoom environments:

```{code-block} python
import gymnasium
from vizdoom import gymnasium_wrapper
env = gymnasium.make("VizdoomDeadlyCorridor-v1")
observation, info = env.reset()
for _ in range(1000):
   action = env.action_space.sample()  # Replace with your policy.
   observation, reward, terminated, truncated, info = env.step(action)

   if terminated or truncated:
      observation, info = env.reset()

env.close()
```

There is also the original ViZDoom API:

```{code-block} python
import os

import vizdoom as vzd
game = vzd.DoomGame()
game.load_config(os.path.join(vzd.scenarios_path, "deadly_corridor.cfg"))
game.init()
for _ in range(1000):
   state = game.get_state()
   action = [False] * game.get_available_buttons_size()  # Replace with your policy.
   reward = game.make_action(action)

   if game.is_episode_finished():
      game.new_episode()

game.close()
```


```{toctree}
:hidden:
:caption: Introduction

introduction/python_quickstart
introduction/apis_and_wrappers
```

```{toctree}
:hidden:
:caption: API

api/python
api/cpp
api/configuration_files
```

```{toctree}
:hidden:
:caption: Environments

environments/default
environments/original_doom_levels
environments/third_party
environments/creating_custom
environments/slade_config
```

```{toctree}
:hidden:
:caption: Dev

dev/dev_guide
dev/building_from_source
```

```{toctree}
:hidden:
:caption: Other

faq/index
citation/index
Original website <https://vizdoom.cs.put.edu.pl/>
```

```{toctree}
:hidden:
:caption: Development

release_notes/index
GitHub <https://github.com/Farama-Foundation/ViZDoom>
Contribute to the Docs <https://github.com/Farama-Foundation/ViZDoom/blob/main/docs/README.md>
Farama Discord <https://discord.gg/PfR7a79FpQ>
```
