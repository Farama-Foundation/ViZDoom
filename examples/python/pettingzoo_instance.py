#!/usr/bin/env python3

#####################################################################
# Example for running a ViZDoom multi-agent scenario as a PettingZoo
# ParallelEnv. Pass a multiplayer config file with --config.
#####################################################################

from argparse import ArgumentParser
from pathlib import Path

import gymnasium
from pettingzoo.utils.wrappers import BaseParallelWrapper

import vizdoom as vzd
from vizdoom import pettingzoo_wrapper


class FragReward(BaseParallelWrapper):
    """Reward changes in FRAGCOUNT for deathmatch configs exposing that variable."""

    def reset(self, seed=None, options=None):
        obs, infos = self.env.reset(seed=seed, options=options)
        self.frags = {agent: info["FRAGCOUNT"] for agent, info in infos.items()}
        return obs, infos

    def step(self, actions):
        obs, rewards, terminated, truncated, infos = self.env.step(actions)
        for agent, info in infos.items():
            current = info["FRAGCOUNT"]
            rewards[agent] = (
                0.0 if info.get("recovery") else current - self.frags[agent]
            )
            self.frags[agent] = current
        return obs, rewards, terminated, truncated, infos


def _print_space(space, indent=0):
    prefix = " " * indent
    if isinstance(space, gymnasium.spaces.Dict):
        print(f"{prefix}Dict:")
        for key, subspace in space.spaces.items():
            print(f"{prefix}  {key}: {subspace}")
    else:
        print(f"{prefix}{space}")


def build_parser():
    parser = ArgumentParser(
        description="Run random rollouts on a ViZDoom PettingZoo ParallelEnv."
    )
    parser.add_argument(
        "--config",
        type=Path,
        default=Path(vzd.scenarios_path) / "multi_duel.cfg",
        help="Multiplayer .cfg path (default: packaged multi_duel.cfg)",
    )
    parser.add_argument("--num-agents", type=int, default=2)
    parser.add_argument(
        "--frag-shaping", action="store_true", help="Use FRAGCOUNT changes as rewards"
    )
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--resolution", type=str, default="640X480")
    parser.add_argument("--skip-frames", type=int, default=4)
    parser.add_argument("--timeout", type=int, default=350)
    parser.add_argument(
        "--render-mode",
        type=str,
        default="human",
        choices=("human", "rgb_array", "none"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--port", type=int, default=5029)
    return parser


def main():
    args = build_parser().parse_args()
    render_mode = None if args.render_mode == "none" else args.render_mode

    env = pettingzoo_wrapper.make(
        config_file=args.config,
        wrappers=[FragReward] if args.frag_shaping else [],
        num_agents=args.num_agents,
        resolution=args.resolution,
        skip_frames=args.skip_frames,
        timeout=args.timeout,
        render_mode=render_mode,
        seed=args.seed,
        port=args.port,
    )

    try:
        agent0 = env.possible_agents[0]
        print("Observation space:")
        _print_space(env.observation_space(agent0), indent=2)
        print("Action space:")
        _print_space(env.action_space(agent0), indent=2)

        for episode in range(args.episodes):
            observations, infos = env.reset(seed=args.seed + episode)
            for idx, agent in enumerate(env.agents):
                env.action_space(agent).seed(args.seed + episode * 100 + idx)

            episode_rewards = dict.fromkeys(env.possible_agents, 0.0)
            steps = 0

            while env.agents:
                actions = {
                    agent: env.action_space(agent).sample() for agent in env.agents
                }
                observations, rewards, terminations, truncations, infos = env.step(
                    actions
                )
                for agent, reward in rewards.items():
                    episode_rewards[agent] += float(reward)
                steps += 1
                if render_mode is not None:
                    env.render()

            summary = ", ".join(
                f"{agent}={episode_rewards[agent]:.2f}" for agent in env.possible_agents
            )
            print(f"Episode {episode + 1}/{args.episodes} ({steps} steps): {summary}")
    finally:
        env.close()


if __name__ == "__main__":
    main()
