"""
Example usage:

pip install vizdoom==1.3.0 \
            benchmarl==1.5.2 \
            torchrl==0.11.1 \
            tensordict==0.11.0 \
            pettingzoo==1.24.3 \
            wandb==0.22.1 \
            gymnasium==0.29.1 \
            pygame-ce==2.5.7 \
            imageio==2.37.3 \
            imageio-ffmpeg==0.6.0 \
            moviepy==2.2.1 \
            opencv-python-headless

python -m paper_repro.pettingzoo_learning
    --algo mappo \
    --scenario health_gathering_multi_agent \
    --total_steps 3000000 \
    --num_agents 2 \
    --num_envs 8 \
    --train_device cuda \
    --sampling_device cpu \
    --buffer_device cpu \
    --evaluation_interval_iters 10 \
    --parallel_collection \
"""

import os
import signal
import sys
from argparse import ArgumentParser, BooleanOptionalAction
from datetime import datetime
from pathlib import Path

import torch
from benchmarl.experiment import ExperimentConfig

import vizdoom as vzd
from vizdoom.pettingzoo_wrapper import COMMUNICATION_SCENARIOS, NO_CHAT_SCENARIOS
from vizdoom.pettingzoo_wrapper.modalities.communication import (
    DEFAULT_ALPHABET_SIZE,
    make_chat_tokens,
)

from .marl.bot_eval_callback import (
    BotEvaluationCallback,
    BotEvaluationRunner,
    run_post_training_bot_eval,
)
from .marl.training import (
    ALGOS,
    DEFAULT_BASE_UDP_PORT,
    FACTORIZED_ALGOS,
    TAG_SCENARIOS,
    VizdoomExperiment,
    VizdoomTask,
    build_bot_eval_config,
    build_model_config,
    override_algo_config,
    override_config,
    override_experiment_config,
    scenario_episode_steps,
)


def main():  # noqa: C901
    ap = ArgumentParser()
    # Env args
    ap.add_argument("--scenario", type=str, default="pitfall_multi_agent")
    ap.add_argument("--num_agents", type=int, default=2)
    ap.add_argument("--resolution", type=str, default="160X120")
    ap.add_argument("--skip_frames", type=int, default=4)
    ap.add_argument(
        "--max_episode_steps",
        type=int,
        default=None,
        help=(
            "Evaluation episode length in agent steps "
            "(defaults to the scenario cfg episode_timeout / skip_frames)"
        ),
    )
    ap.add_argument("--async-mode", action=BooleanOptionalAction, default=False)
    ap.add_argument("--host_address", type=str, default="127.0.0.1")
    ap.add_argument("--base_port", type=int, default=DEFAULT_BASE_UDP_PORT)
    ap.add_argument("--netmode", type=int, default=0)
    ap.add_argument("--ticrate", type=int, default=None)
    ap.add_argument("--verbose", action="store_true", default=False)
    ap.add_argument(
        "--daemon", dest="daemon", action=BooleanOptionalAction, default=True
    )
    ap.add_argument(
        "--vector_obs",
        action=BooleanOptionalAction,
        default=False,
        help="Give agents direct access to other agents' hidden numeric game state.",
    )
    ap.add_argument(
        "--reward_mode",
        type=str,
        default="individual",
        choices=["individual", "shared"],
    )
    ap.add_argument(
        "--shared_reward_agg", type=str, default="sum", choices=["sum", "mean"]
    )
    ap.add_argument(
        "--continuous_actions",
        action=BooleanOptionalAction,
        default=False,
        help=(
            "Use a per-button continuous Box action space (thresholded at 0.5) even "
            "without delta buttons, as in the original health gathering runs. "
            "Default keeps the discrete button-combination action space."
        ),
    )
    ap.add_argument(
        "--wandb_tags",
        type=str,
        nargs="*",
        default=[],
        help="Tags to attach to the wandb run",
    )

    # Communication config
    ap.add_argument("--communication", action=BooleanOptionalAction, default=True)
    ap.add_argument(
        "--alphabet-size",
        type=int,
        default=DEFAULT_ALPHABET_SIZE,
        help="1-64 arbitrary symbols plus silence",
    )
    ap.add_argument(
        "--message-entropy-coef",
        type=float,
        default=0.05,
        help=(
            "Entropy coefficient of the message head, kept separate from --entropy_coef and usually larger:"
            "the head has no gradient signal until the receiver reacts, so it otherwise collapses to one token"
        ),
    )
    ap.add_argument("--stage-reward", type=float, default=1.0)
    ap.add_argument(
        "--clue-reward",
        type=float,
        default=0.0,
        help="Optional shared reward for first clue observation per episode",
    )
    ap.add_argument("--success-reward", type=float, default=10.0)
    ap.add_argument("--wrong-press-penalty", type=float, default=1.0)
    ap.add_argument("--timeout-penalty", type=float, default=20.0)
    ap.add_argument("--step-cost", type=float, default=0.01)

    # Train args
    ap.add_argument("--algo", type=str, default="mappo", choices=list(ALGOS))
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--total_steps", type=float, default=1e6)
    ap.add_argument(
        "--train_device",
        type=str,
        default="cuda" if torch.cuda.is_available() else "cpu",
    )
    ap.add_argument("--sampling_device", type=str, default="cpu")
    ap.add_argument("--buffer_device", type=str, default="cpu")
    ap.add_argument("--rollout_steps", type=int, default=2048)
    ap.add_argument("--batch_size", type=int, default=2048)
    ap.add_argument(
        "--off_policy_memory_size", type=int, default=16384
    )  # 2048 batch * 8 optimizer steps
    ap.add_argument("--lr", type=float, default=5e-5)
    ap.add_argument("--gamma", type=float, default=0.99)
    ap.add_argument("--gae_lambda", type=float, default=0.95)
    ap.add_argument("--clip_eps", type=float, default=0.1)
    ap.add_argument("--entropy_coef", type=float, default=0.01)
    ap.add_argument("--vf_coef", type=float, default=1.0)
    ap.add_argument("--num_minibatches", type=int, default=4)
    ap.add_argument("--num_epochs", type=int, default=8)
    ap.add_argument("--frame_stack", type=int, default=4)
    ap.add_argument("--optimizer_steps", type=int, default=8)
    ap.add_argument("--num_envs", type=int, default=64)
    ap.add_argument("--parallel_collection", action=BooleanOptionalAction, default=True)
    ap.add_argument(
        "--share_policy_params",
        action=BooleanOptionalAction,
        default=None,
        help=(
            "Share actor parameters between agents. Defaults to false for "
            "asymmetric hide-and-seek/tag scenarios and true for other scenarios."
        ),
    )
    ap.add_argument(
        "--share_critic_params",
        action=BooleanOptionalAction,
        default=None,
        help=(
            "Share critic parameters between agents. Defaults to false for "
            "asymmetric hide-and-seek/tag scenarios and true for other scenarios."
        ),
    )
    ap.add_argument(
        "--double_buffer",
        action=BooleanOptionalAction,
        default=True,
        help=("policy inference in 1/2 of envs overlaps, env stepping the other 1/2."),
    )
    ap.add_argument(
        "--checkpoint_every",
        type=int,
        default=0,
        help=(
            "Checkpoint every N rollouts during training. 0 (default) only saves "
            "a checkpoint at the end of training."
        ),
    )
    ap.add_argument(
        "--keep_checkpoints_num",
        type=int,
        default=1,
        help="How many checkpoints to keep (0 = keep all)",
    )
    ap.add_argument(
        "--save_folder", type=str, default=None
    )  # add because this is native benchmarl config
    ap.add_argument(
        "--save_replay_buffer",
        action=BooleanOptionalAction,
        default=False,
        help=(
            "Include replay buffers in checkpoints. This lets exact off-policy resume but can create really heavy checkpoint files for image observations."
        ),
    )

    # Benchmarl evaluation (independent of bot/validity evaluation and video)
    ap.add_argument("--evaluation", action=BooleanOptionalAction, default=True)
    ap.add_argument("--evaluation_episodes", type=int, default=5)
    ap.add_argument(
        "--evaluation_interval_iters",
        type=int,
        default=100,
        help="Evaluate (and record+upload video) initially and every N rollout batches",
    )

    # Video recording
    ap.add_argument("--enable_video", action=BooleanOptionalAction, default=True)
    ap.add_argument("--video_fps", type=int, default=35)
    ap.add_argument(
        "--render_mode", type=str, default="rgb_array", choices=["rgb_array", "human"]
    )

    # learned policy vs. bot evaluation for deathmatch
    ap.add_argument("--bot_eval", action="store_true")
    ap.add_argument(
        "--bot_eval_interval_episodes",
        type=int,
        default=100,
        help="Run every N episodes",
    )
    ap.add_argument(
        "--bot_eval_screening_episodes",
        type=int,
        default=10,
        help="Number of valid episodes for each difficulty",
    )
    ap.add_argument(
        "--bot_eval_screening_max_attempts",
        type=int,
        default=20,
        help="Max attempts each difficulty, including invalid runs",
    )
    ap.add_argument(
        "--bot_eval_final_episodes",
        type=int,
        default=50,
        help="Number of valid episodes for final evaluation",
    )
    ap.add_argument(
        "--bot_eval_final_max_attempts",
        type=int,
        default=100,
        help="Max attempts for each difficulty",
    )
    ap.add_argument(
        "--bot_eval_seed",
        type=int,
        default=42,
        help="Base seed for evaluation",
    )
    ap.add_argument(
        "--bot_eval_video_dir",
        type=str,
        default="bot_eval_videos",
        help="Directory for final evaluation videos",
    )
    ap.add_argument(
        "--bot_eval_scenario",
        type=str,
        default=None,
        help="Scenario for bot evaluation (defaults to the training scenario)",
    )
    ap.add_argument(
        "--bot_eval_scenario_config",
        type=str,
        default=None,
        help="Explicit .cfg path for bot evaluation, overriding scenario lookup",
    )
    ap.add_argument(
        "--bot_eval_num_bots",
        type=int,
        default=1,
        help="Bots spawned against the learner (1 is a duel)",
    )
    ap.add_argument(
        "--bot_eval_episode_timeout",
        type=int,
        default=None,
        help="Override episode timeout in tics (defaults to the scenario cfg)",
    )
    ap.add_argument(
        "--bot_eval_allow_non_deathmatch",
        action="store_true",
        help="Skip the deathmatch check on the evaluation scenario",
    )
    args = ap.parse_args()
    chat_tokens = make_chat_tokens(args.alphabet_size)
    if args.message_entropy_coef < 0:
        raise ValueError("--message-entropy-coef must be nonnegative")
    if args.scenario in COMMUNICATION_SCENARIOS:
        if args.num_agents != 2 or args.algo not in FACTORIZED_ALGOS:
            raise ValueError(f"{args.scenario} requires two agents and IPPO/MAPPO")
        if args.bot_eval or args.async_mode:
            raise ValueError(
                f"{args.scenario} requires synchronous play without duel bot eval"
            )
    if args.scenario in NO_CHAT_SCENARIOS:
        # Both agents move and nobody talks. make() enforces this as well.
        args.communication = False
    asymmetric = args.scenario in ("multi_duel_hide_and_seek", *TAG_SCENARIOS)
    if args.share_policy_params is None:
        args.share_policy_params = not asymmetric
    if args.share_critic_params is None:
        args.share_critic_params = not asymmetric
    if args.scenario in TAG_SCENARIOS:
        if args.num_agents != 4:
            raise ValueError("Simple Tag requires exactly 4 agents")
        if args.algo not in ("ippo", "mappo"):
            raise ValueError(
                "Simple Tag supports IPPO/MAPPO, not cooperative value mixing"
            )
        if args.share_policy_params or args.share_critic_params:
            raise ValueError(
                "Simple Tag requires separate hunter/prey actor and critic parameters"
            )
        if args.bot_eval:
            raise ValueError(
                "The duel bot evaluator does not support four-player Simple Tag"
            )
    if args.scenario == "multi_duel_hide_and_seek" and args.num_agents != 2:
        raise ValueError("multi_duel_hide_and_seek requires exactly 2 agents")
    if args.bot_eval_screening_max_attempts < args.bot_eval_screening_episodes:
        raise ValueError("screening attempts must cover the requested valid episodes")
    if args.bot_eval_final_max_attempts < args.bot_eval_final_episodes:
        raise ValueError("final attempts must cover the requested valid episodes")
    if args.bot_eval_num_bots < 1:
        raise ValueError("bot_eval_num_bots must be at least 1")
    if args.bot_eval_episode_timeout is not None and args.bot_eval_episode_timeout < 1:
        raise ValueError("bot_eval_episode_timeout must be positive")

    if args.frame_stack < 1:
        raise ValueError("--frame_stack must be at least 1")

    if args.evaluation_episodes < 1 or args.evaluation_interval_iters < 1:
        raise ValueError("Evaluation episodes and interval must be positive")

    if args.checkpoint_every < 0:
        raise ValueError("--checkpoint_every must be nonnegative")
    if args.max_episode_steps is not None and args.max_episode_steps < 1:
        raise ValueError("--max_episode_steps must be positive")
    if args.continuous_actions and args.scenario in COMMUNICATION_SCENARIOS:
        raise ValueError(
            f"{args.scenario} uses the factorized discrete policy, not --continuous_actions"
        )

    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)

    if not args.async_mode and args.ticrate is not None:
        raise ValueError("--ticrate can only be set when --async-mode is enabled")
    args.ticrate = (
        int(args.ticrate) if args.ticrate is not None else vzd.DEFAULT_TICRATE
    )
    callbacks = []
    bot_eval_runner = None
    if args.bot_eval:
        bot_eval_config = build_bot_eval_config(args)
        bot_eval_runner = BotEvaluationRunner(bot_eval_config)
        callbacks.append(
            BotEvaluationCallback(
                interval_episodes=bot_eval_config.interval_episodes,
                runner=bot_eval_runner,
            )
        )
    root_path = Path(__file__).resolve().parents[1]
    checkpoints_path = (
        Path(args.save_folder) if args.save_folder else root_path / "checkpoints"
    )
    Path(checkpoints_path).mkdir(parents=True, exist_ok=True)
    run_timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    run_id = (
        f"{args.algo}_{args.scenario}"
        f"_{args.num_agents}agents_{args.num_envs}envs"
        f"_seed{args.seed}_{run_timestamp}"
    )
    if args.scenario in COMMUNICATION_SCENARIOS:
        run_id += (
            f"_symbols{len(chat_tokens) - 1}"
            f"_{'chat' if args.communication else 'nochat'}"
        )
    # PID keeps runs launched in the same second (e.g. HPC arrays) from colliding
    run_id += f"_{os.getpid()}"
    if args.algo not in ALGOS:
        raise NotImplementedError(
            f"{args.algo} is not currently implemented in this script"
        )

    algo_cfg = override_algo_config(args)

    model_cfg = build_model_config(args.scenario)
    critic_cfg = build_model_config(args.scenario)

    exp_cfg = ExperimentConfig.get_from_yaml()
    is_on_policy = algo_cfg.on_policy()

    # compute any derived values first
    on_policy_minibatch_size = max(1, args.batch_size // max(1, args.num_minibatches))

    overrides = override_experiment_config(
        args,
        on_policy=is_on_policy,
        on_policy_minibatch_size=on_policy_minibatch_size,
    )
    overrides["save_folder"] = str(checkpoints_path)
    override_config(exp_cfg, overrides)
    exp_cfg.keep_checkpoints_num = args.keep_checkpoints_num or None

    # keep eval interval aligned with horizon (collector-friendly)
    h = exp_cfg.collected_frames_per_batch(is_on_policy)
    if h and exp_cfg.evaluation_interval % h != 0:
        exp_cfg.evaluation_interval = ((exp_cfg.evaluation_interval + h - 1) // h) * h

    task_cfg = {
        "scenario": args.scenario,
        "num_agents": args.num_agents,
        "resolution": args.resolution,
        "skip_frames": args.skip_frames,
        "frame_stack": args.frame_stack,
        "async_mode": args.async_mode,
        "render_mode": args.render_mode,
        "host_address": args.host_address,
        "base_port": args.base_port,
        "netmode": args.netmode,
        "ticrate": args.ticrate,
        "enable_video": args.enable_video,
        "video_fps": args.video_fps,
        "sampling_device": args.sampling_device,
        "daemon": args.daemon,
        "verbose": args.verbose,
        "run_id": run_id,
        "double_buffer": args.double_buffer,
        "communication": args.communication,
        "chat_tokens": chat_tokens,
        "reward_kwargs": {
            "clue_reward": args.clue_reward,
            "stage_reward": args.stage_reward,
            "success_reward": args.success_reward,
            "wrong_press_penalty": args.wrong_press_penalty,
            "timeout_penalty": args.timeout_penalty,
            "step_cost": args.step_cost,
        },
        "wandb_tags": args.wandb_tags,
        "vector_obs": args.vector_obs,
        "reward_mode": args.reward_mode,
        "shared_reward_agg": args.shared_reward_agg,
        "continuous_actions": args.continuous_actions,
    }
    # Evaluation length in agent steps. Not "timeout": make() passes that to the engine in tics.
    max_episode_steps = args.max_episode_steps or scenario_episode_steps(
        args.scenario, args.skip_frames
    )
    if max_episode_steps is not None:
        task_cfg["max_episode_steps"] = max_episode_steps
    task = VizdoomTask(task_cfg)

    experiment = VizdoomExperiment(
        task=task,
        algorithm_config=algo_cfg,
        model_config=model_cfg,
        critic_model_config=critic_cfg,
        seed=args.seed,
        config=exp_cfg,
        callbacks=callbacks,
    )
    print(f"Actor model: {type(model_cfg).__name__}", flush=True)
    for group, policy in experiment.group_policies.items():
        print(
            f"Actor parameters ({group}): {sum(p.numel() for p in policy.parameters()):,}",
            flush=True,
        )
    if bot_eval_runner is not None:
        bot_eval_runner.metric_logger = (
            lambda payload, step=None: experiment.logger.log(payload, step=step)
        )

    Path(str(exp_cfg.save_folder)).mkdir(parents=True, exist_ok=True)
    # Turn SIGTERM into SystemExit so run() marks the wandb run as failed
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    # experiment.run() already closes the collector/envs at close(), but we dont call finish() so bot evaluation can be run and uploaded the videos.
    experiment.run()
    try:
        if bot_eval_runner is not None:
            run_post_training_bot_eval(experiment.folder_name, bot_eval_runner.config)
    finally:
        try:
            import wandb

            checkpoints = sorted(
                (experiment.folder_name / "checkpoints").glob("*.pt"),
                key=lambda p: (
                    (
                        int(p.stem.removeprefix("checkpoint_"))
                        if p.stem.startswith("checkpoint_")
                        and p.stem.removeprefix("checkpoint_").isdigit()
                        else -1
                    ),
                    p.name,
                ),
            )
            if not checkpoints:
                raise RuntimeError("Training completed without a final checkpoint")
            artifact = wandb.Artifact(f"{run_id}-checkpoint", type="model")
            artifact.add_file(str(checkpoints[-1]), name=checkpoints[-1].name)
            artifact.add_file(
                str(experiment.folder_name / "config.pkl"), name="config.pkl"
            )
            wandb.log_artifact(artifact, aliases=["latest"])
        finally:
            experiment.logger.finish()


if __name__ == "__main__":
    main()
