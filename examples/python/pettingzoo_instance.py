#!/usr/bin/env python3

#####################################################################
# Example for running a ViZDoom multi-agent scenario as a PettingZoo
# ParallelEnv. Supports any built-in scenario (--scenario) or custom
# config file (--config).
#####################################################################

from argparse import ArgumentParser

import gymnasium

from vizdoom import pettingzoo_wrapper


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
        "--scenario",
        type=str,
        default=None,
        choices=pettingzoo_wrapper.list_scenarios(),
        help="Built-in multi-agent scenario (default: multi_duel when --config is omitted; "
        "note: simple_tag / simple_tag_audio require --num-agents 4)",
    )
    parser.add_argument(
        "--config",
        type=str,
        default=None,
        help="Path to a custom ViZDoom .cfg file (overrides --scenario default)",
    )
    parser.add_argument("--num-agents", type=int, default=2)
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
    parser.add_argument(
        "--reward-mode",
        type=str,
        default="individual",
        choices=("individual", "shared"),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--port", type=int, default=5029)
    return parser


def main():
    args = build_parser().parse_args()
    scenario = (
        args.scenario
        if args.scenario is not None
        else (None if args.config is not None else "multi_duel")
    )
    render_mode = None if args.render_mode == "none" else args.render_mode

    env = pettingzoo_wrapper.make(
        scenario=scenario,
        config_file=args.config,
        num_agents=args.num_agents,
        resolution=args.resolution,
        skip_frames=args.skip_frames,
        timeout=args.timeout,
        render_mode=render_mode,
        reward_mode=args.reward_mode,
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
