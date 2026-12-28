#!/usr/bin/env python3

#####################################################################
# Example how to test Gymnasium environment yourself using ViZDoom in SPECTATOR mode.
# In SPECTATOR mode YOU play Doom and the script prints rewards and info.
#####################################################################

from argparse import ArgumentParser

import gymnasium

import vizdoom as vzd

# Importing the wrapper registers the ViZDoom environments in Gymnasium, so it should be imported before creating the environment
from vizdoom import gymnasium_wrapper  # noqa


DEFAULT_ENV = "VizdoomFreedoom1E1M1-S3-v0"
AVAILABLE_ENVS = [env for env in gymnasium.envs.registry.keys() if "Vizdoom" in env]  # type: ignore


if __name__ == "__main__":
    parser = ArgumentParser("ViZDoom example showing how to use Gymnasium wrapper.")
    parser.add_argument(
        dest="env",
        default=DEFAULT_ENV,
        nargs="?",
        choices=AVAILABLE_ENVS,
        help="Name of the environment to play",
    )

    # Create the Gymnasium environment
    env = gymnasium.make(
        # Env ID, render_mode and frame_skip can be changed as needed
        parser.parse_args().env,
        mode=vzd.Mode.SPECTATOR,  # Set spectator mode to allow human play
        window_visible=True,  # Ensure the game window is visible for spectator mode to capture inputs
        screen_resolution=vzd.ScreenResolution.RES_800X600,  # Increase screen resolution for better experience
    )

    # Rendering random rollouts for ten episodes
    for _ in range(10):
        done = False
        obs, info = env.reset(seed=42)
        i = 0
        while not done:
            obs, rew, terminated, truncated, info = env.step(
                env.action_space.sample()
            )  # In spectator mode actions will be ignored, but we need to call step to advance the game (this mode is kind of hack for envs testing)
            done = terminated or truncated
            print(
                f"State #{i} | Terminated: {terminated} | Truncated: {truncated} | Reward: {rew} | Info: {info}"
            )
            i += 1

    env.close()
