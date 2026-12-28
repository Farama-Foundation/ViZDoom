#!/usr/bin/env python3

#####################################################################
# Minimal pure-PyTorch multi-agent Actor-Critic (PPO) example using
# ViZDoom's PettingZoo ParallelEnv wrapper.
#
# Requires:
#   pip install torch pettingzoo
#
# Scoped to single-environment scenarios with homogeneous RGB Box
# observations and Discrete action spaces (e.g. multi_duel,
# health_gathering_multi_agent, remedy_rush_multi_agent,
# pitfall_multi_agent, simple_tag with --num-agents 4, or custom
# .cfg files). For multi-modal Dict observations (audio/vector/chat)
# or continuous/MultiDiscrete actions, swap the CNN encoder or action
# head below (see paper_repro/ for full BenchMARL multi-modal runs).
#####################################################################

from argparse import ArgumentParser

import gymnasium
import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from vizdoom import pettingzoo_wrapper


class SharedActorCritic(nn.Module):
    """Lightweight shared-parameter CNN actor-critic for RGB HWC observations."""

    def __init__(self, obs_shape: tuple[int, int, int], num_actions: int) -> None:
        super().__init__()
        h, w, c = obs_shape
        self.encoder = nn.Sequential(
            nn.Conv2d(c, 32, kernel_size=8, stride=4),
            nn.ReLU(),
            nn.Conv2d(32, 64, kernel_size=4, stride=2),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, stride=1),
            nn.ReLU(),
            nn.Flatten(),
        )
        with torch.no_grad():
            flat_dim = self.encoder(torch.zeros(1, c, h, w)).shape[1]
        self.head = nn.Sequential(nn.Linear(flat_dim, 256), nn.ReLU())
        self.actor = nn.Linear(256, num_actions)
        self.critic = nn.Linear(256, 1)

    def forward(self, obs_hwc: torch.Tensor):
        x = obs_hwc.permute(0, 3, 1, 2).float() / 255.0
        hidden = self.head(self.encoder(x))
        return self.actor(hidden), self.critic(hidden).squeeze(-1)


def compute_gae(
    rewards: torch.Tensor,
    values: torch.Tensor,
    dones: torch.Tensor,
    next_value: torch.Tensor,
    gamma: float,
    gae_lambda: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute GAE advantages and returns, stopping recursion at episode boundaries."""
    steps, n_agents = rewards.shape
    advantages = torch.zeros_like(rewards)
    last_gae = torch.zeros(n_agents, dtype=rewards.dtype, device=rewards.device)
    for t in reversed(range(steps)):
        non_terminal = 1.0 - dones[t]
        bootstrap = next_value if t == steps - 1 else values[t + 1]
        delta = rewards[t] + gamma * bootstrap * non_terminal - values[t]
        last_gae = delta + gamma * gae_lambda * non_terminal * last_gae
        advantages[t] = last_gae
    return advantages, advantages + values


def validate_spaces(env) -> tuple[tuple[int, int, int], int]:
    """Ensure every agent has a matching 3D RGB Box obs space and Discrete action space."""
    obs_space = env.observation_space(env.possible_agents[0])
    act_space = env.action_space(env.possible_agents[0])
    if not isinstance(obs_space, gymnasium.spaces.Box) or len(obs_space.shape) != 3:
        raise ValueError(
            f"This minimal example expects a 3D HWC Box observation space, got {obs_space!r}. "
            "Extend SharedActorCritic for Dict (audio/vector/chat) observations."
        )
    if not isinstance(act_space, gymnasium.spaces.Discrete):
        raise ValueError(
            f"This minimal example expects a Discrete action space, got {act_space!r}. "
            "Extend the policy head for continuous Box or MultiDiscrete actions."
        )
    for agent in env.possible_agents[1:]:
        if (
            env.observation_space(agent) != obs_space
            or env.action_space(agent) != act_space
        ):
            raise ValueError(
                "All agents must share identical observation and action spaces."
            )
    return tuple(int(d) for d in obs_space.shape), int(act_space.n)


def build_parser() -> ArgumentParser:
    parser = ArgumentParser(
        description="Train a shared-policy PyTorch PPO agent on a ViZDoom PettingZoo env."
    )
    parser.add_argument(
        "--scenario",
        type=str,
        default=None,
        choices=pettingzoo_wrapper.list_scenarios(),
        help="Built-in scenario (default: multi_duel when --config is omitted)",
    )
    parser.add_argument("--config", type=str, default=None, help="Custom .cfg path")
    parser.add_argument("--num-agents", type=int, default=2)
    parser.add_argument("--resolution", type=str, default="160X120")
    parser.add_argument("--skip-frames", type=int, default=4)
    parser.add_argument("--frame-stack", type=int, default=1)
    parser.add_argument("--timeout", type=int, default=None)
    parser.add_argument(
        "--reward-mode",
        type=str,
        default="individual",
        choices=("individual", "shared"),
    )
    parser.add_argument("--total-steps", type=int, default=4096)
    parser.add_argument("--rollout-steps", type=int, default=64)
    parser.add_argument("--update-epochs", type=int, default=4)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--gamma", type=float, default=0.99)
    parser.add_argument("--gae-lambda", type=float, default=0.95)
    parser.add_argument("--clip-eps", type=float, default=0.2)
    parser.add_argument("--entropy-coef", type=float, default=0.01)
    parser.add_argument("--value-coef", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--port", type=int, default=5029)
    return parser


def main() -> None:
    args = build_parser().parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device(args.device)

    scenario = (
        args.scenario
        if args.scenario is not None
        else (None if args.config is not None else "multi_duel")
    )

    env = pettingzoo_wrapper.make(
        scenario=scenario,
        config_file=args.config,
        num_agents=args.num_agents,
        resolution=args.resolution,
        skip_frames=args.skip_frames,
        frame_stack=args.frame_stack,
        timeout=args.timeout,
        reward_mode=args.reward_mode,
        seed=args.seed,
        port=args.port,
    )

    try:
        obs_shape, num_actions = validate_spaces(env)
        agents = list(env.possible_agents)
        n_agents = len(agents)

        model = SharedActorCritic(obs_shape, num_actions).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)

        obs_dict, _ = env.reset(seed=args.seed)
        ep_returns = np.zeros(n_agents, dtype=np.float64)
        completed_episodes = 0
        total_steps = 0

        while total_steps < args.total_steps:
            batch_steps = min(args.rollout_steps, args.total_steps - total_steps)
            buf_obs = torch.zeros(
                (batch_steps, n_agents, *obs_shape), dtype=torch.uint8
            )
            buf_act = torch.zeros((batch_steps, n_agents), dtype=torch.long)
            buf_logp = torch.zeros((batch_steps, n_agents), dtype=torch.float32)
            buf_rew = torch.zeros((batch_steps, n_agents), dtype=torch.float32)
            buf_val = torch.zeros((batch_steps, n_agents), dtype=torch.float32)
            buf_done = torch.zeros((batch_steps, n_agents), dtype=torch.float32)

            last_step_done = False
            for t in range(batch_steps):
                obs_batch = torch.as_tensor(
                    np.stack([obs_dict[a] for a in agents]), dtype=torch.uint8
                )
                with torch.no_grad():
                    logits, values = model(obs_batch.to(device))
                    dist = Categorical(logits=logits)
                    actions = dist.sample()
                    log_probs = dist.log_prob(actions)

                action_dict = {
                    agent: int(actions[i].item()) for i, agent in enumerate(agents)
                }
                next_obs, rewards, terminations, truncations, _ = env.step(action_dict)

                step_rews = np.array(
                    [float(rewards[a]) for a in agents], dtype=np.float32
                )
                step_dones = np.array(
                    [bool(terminations[a] or truncations[a]) for a in agents],
                    dtype=np.float32,
                )
                buf_obs[t] = obs_batch
                buf_act[t] = actions.cpu()
                buf_logp[t] = log_probs.cpu()
                buf_rew[t] = torch.from_numpy(step_rews)
                buf_val[t] = values.cpu()
                buf_done[t] = torch.from_numpy(step_dones)

                ep_returns += step_rews
                total_steps += 1
                last_step_done = not env.agents

                if last_step_done:
                    completed_episodes += 1
                    ret_str = ", ".join(
                        f"{a}={ep_returns[i]:.2f}" for i, a in enumerate(agents)
                    )
                    print(
                        f"[step {total_steps}] episode {completed_episodes} finished: {ret_str}"
                    )
                    ep_returns[:] = 0.0
                    obs_dict, _ = env.reset()
                else:
                    obs_dict = next_obs

            # Bootstrap ONLY from a live non-terminal rollout cut; never from zero terminal or reset frames.
            if last_step_done:
                next_value = torch.zeros(n_agents, dtype=torch.float32)
            else:
                with torch.no_grad():
                    live_obs = torch.as_tensor(
                        np.stack([obs_dict[a] for a in agents]), dtype=torch.uint8
                    ).to(device)
                    _, next_v = model(live_obs)
                    next_value = next_v.cpu()

            advantages, returns = compute_gae(
                buf_rew, buf_val, buf_done, next_value, args.gamma, args.gae_lambda
            )
            flat_obs = buf_obs.reshape(-1, *obs_shape).to(device)
            flat_act = buf_act.reshape(-1).to(device)
            flat_old_logp = buf_logp.reshape(-1).to(device)
            flat_adv = advantages.reshape(-1).to(device)
            flat_ret = returns.reshape(-1).to(device)
            if flat_adv.numel() > 1:
                flat_adv = (flat_adv - flat_adv.mean()) / (flat_adv.std() + 1e-8)

            loss_val = 0.0
            for _ in range(args.update_epochs):
                logits, values = model(flat_obs)
                dist = Categorical(logits=logits)
                new_logp = dist.log_prob(flat_act)
                ratio = (new_logp - flat_old_logp).exp()
                surr1 = ratio * flat_adv
                surr2 = ratio.clamp(1.0 - args.clip_eps, 1.0 + args.clip_eps) * flat_adv
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = nn.functional.mse_loss(values, flat_ret)
                entropy = dist.entropy().mean()
                loss = (
                    policy_loss
                    + args.value_coef * value_loss
                    - args.entropy_coef * entropy
                )
                optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 0.5)
                optimizer.step()
                loss_val = float(loss.item())

            print(
                f"[step {total_steps}/{args.total_steps}] "
                f"loss={loss_val:.4f} mean_step_reward={float(buf_rew.mean()):.4f}"
            )
    finally:
        env.close()


if __name__ == "__main__":
    main()
