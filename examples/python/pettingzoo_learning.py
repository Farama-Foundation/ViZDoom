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

python -m examples.python.pettingzoo_learning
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
import time
from argparse import ArgumentParser, BooleanOptionalAction
from collections import deque
from dataclasses import fields
from datetime import datetime
from pathlib import Path
from typing import Any, Optional

import numpy as np
import torch
from benchmarl.algorithms import IppoConfig, MasacConfig, QmixConfig
from benchmarl.algorithms.mappo import MappoConfig
from benchmarl.environments import TaskClass
from benchmarl.experiment import Experiment, ExperimentConfig
from benchmarl.experiment.logger import Logger
from benchmarl.models import CnnConfig
from benchmarl.utils import seed_everything
from tensordict import TensorDictBase
from torch import nn
from torchrl.data import Composite
from torchrl.data.tensor_specs import UnboundedContinuous
from torchrl.envs import Compose, EnvBase, RemoveEmptySpecs, TransformedEnv
from torchrl.envs.libs.pettingzoo import MarlGroupMapType, PettingZooWrapper
from torchrl.envs.transforms import (
    ObservationTransform,
    RenameTransform,
    SelectTransform,
)
from torchrl.envs.transforms.utils import _set_missing_tolerance
from torchrl.record.loggers.wandb import WandbLogger

import vizdoom as vzd
from pettingzoo_wrapper import COMMUNICATION_SCENARIOS, NO_CHAT_SCENARIOS, make
from pettingzoo_wrapper.audio_visual_models import AudioVisualCnnConfig
from pettingzoo_wrapper.base_env_common import TRAINING_RESPAWN_DELAY
from pettingzoo_wrapper.bot_eval_callback import (
    BotEvaluationCallback,
    BotEvaluationRunner,
    run_post_training_bot_eval,
)
from pettingzoo_wrapper.bot_eval_types import BotEvalConfig
from pettingzoo_wrapper.communication import DEFAULT_ALPHABET_SIZE, make_chat_tokens
from pettingzoo_wrapper.communication_diagnostics import render_communication_frame
from pettingzoo_wrapper.factorized_policy import (
    FactorizedIppoConfig,
    FactorizedMappoConfig,
)
from pettingzoo_wrapper.hide_and_seek_metrics import hide_and_seek_success_metrics
from pettingzoo_wrapper.rollout_worker import RolloutWorker
from pettingzoo_wrapper.streaming_evaluation import streaming_evaluation
from pettingzoo_wrapper.text_visual_models import TextVisualCnnConfig
from pettingzoo_wrapper.utils import discover_buttons


DEFAULT_BASE_UDP_PORT = 40300
SLOT_PORT_STRIDE = 100
ENV_INSTANCE_INDEX_BASE = 100
TAG_SCENARIOS = ("simple_tag", "simple_tag_audio")


class WandbLoggingWrapper(Logger):
    env_step_metric = "_env_steps"

    def __init__(
        self,
        *args,
        skip_frames: int = 1,
        **kwargs,
    ):
        super().__init__(*args, **kwargs)
        self._skip_frames = max(1, int(skip_frames))
        self._ticrate = vzd.DEFAULT_TICRATE
        self._env_steps = 0  # decisions == total_frames (the step axis)
        self._engine_frames = 0  # decisions * skip_frames (raw frame count)
        self._fps_samples = deque(maxlen=12)
        self._has_wandb_logger = any(
            isinstance(logger, WandbLogger) for logger in self.loggers
        )
        self._pending_metrics = None
        if self._has_wandb_logger:
            import wandb

            wandb.define_metric(self.env_step_metric, hidden=True)
            wandb.define_metric("*", step_metric=self.env_step_metric)

    def _prepare_iteration_metrics(self, total_frames: int):
        self._env_steps = int(total_frames)
        self._engine_frames = self._env_steps * self._skip_frames
        self._pending_metrics = None
        now = time.perf_counter()
        self._fps_samples.append((now, self._engine_frames))
        if len(self._fps_samples) > 1:
            t0, engine_frames0 = self._fps_samples[0]
            delta_time = now - t0
            delta_engine_frames = self._engine_frames - engine_frames0
            if delta_time > 0 and delta_engine_frames > 0:
                self._pending_metrics = {
                    "counters/wallclock_fps": float(delta_engine_frames / delta_time)
                }

    def _add_fps(self, dict_to_log):
        payload = dict(dict_to_log)
        if self._pending_metrics is not None:
            payload.update(self._pending_metrics)
        collection_profile = getattr(self, "_collection_profile", None)
        if callable(collection_profile):
            payload.update(collection_profile())

        collection_time = payload.get("timers/collection_time")
        current_frames = payload.get("counters/current_frames")
        if (
            collection_time is not None
            and current_frames is not None
            and collection_time > 0
        ):
            payload["counters/fps"] = (
                float(current_frames) * self._skip_frames / float(collection_time)
            )
        payload["counters/engine_frames"] = float(self._engine_frames)
        return payload

    def log_collection(
        self, batch: TensorDictBase, task: TaskClass, total_frames: int, step: int
    ):
        self._prepare_iteration_metrics(total_frames)
        policy_metrics = {}
        for group in self.group_map:
            action = batch.get((group, "action"), None)
            if action is not None:
                if not action.is_floating_point():
                    if task.config["scenario"] in COMMUNICATION_SCENARIOS:
                        # Factorized action [motor, message]: log the chat attempt rate.
                        message = action[..., 1].long()
                        policy_metrics[f"collection/{group}/chat_attempt_rate"] = (
                            (message != 0).float().mean().item()
                        )
                        continue
                    for action_index, button in enumerate(task.action_buttons):
                        pressed = ((action.long() >> action_index) & 1).float()
                        policy_metrics[
                            f"collection/{group}/{button.name.lower()}_rate"
                        ] = float(pressed.mean().item())
        if policy_metrics:
            self._pending_metrics = {
                **(self._pending_metrics or {}),
                **policy_metrics,
            }
        return super().log_collection(
            batch=batch,
            task=task,
            total_frames=total_frames,
            step=step,
        )

    def _log_individual_and_group_rewards(
        self,
        group: str,
        batch: TensorDictBase,
        global_done: torch.Tensor,
        any_episode_ended: bool,
        to_log: dict[str, torch.Tensor],
        prefix: str = "collection",
        log_individual_agents: bool = True,
    ) -> torch.Tensor:
        return super()._log_individual_and_group_rewards(
            group=group,
            batch=batch,
            global_done=global_done,
            any_episode_ended=any_episode_ended,
            to_log=to_log,
            prefix=prefix,
            log_individual_agents=True,
        )

    def _log_global_episode_reward(
        self,
        episode_rewards: list[torch.Tensor],
        to_log: dict[str, torch.Tensor],
        prefix: str,
    ) -> torch.Tensor:
        if prefix == "collection" and len(episode_rewards) == 1:
            return episode_rewards[0]
        return super()._log_global_episode_reward(
            episode_rewards=episode_rewards,
            to_log=to_log,
            prefix=prefix,
        )

    def _communication_metrics(self, rollouts):
        metrics = {}
        for group in self.group_map:
            for name in (
                "communication_success",
                "communication_stages_completed",
                "communication_wrong_presses",
                "communication_messages_attempted",
                "communication_messages_sent",
                "communication_chat_lines_received",
                "communication_round_seconds",
                "communication_outcome_code",
            ):
                values = [
                    rollout.get(("next", group, "info", name), None)
                    for rollout in rollouts
                ]
                if all(value is not None for value in values):
                    terminal = torch.stack([value[-1].float() for value in values])
                    if name == "communication_outcome_code":
                        metrics["eval/communication/invalid_fraction"] = (
                            (terminal == 3).float().mean()
                        )
                    else:
                        metrics[
                            f"eval/communication/{name.removeprefix('communication_')}"
                        ] = terminal.mean()
            clue_values = [
                rollout.get(("next", group, "info", "communication_clue_seen"), None)
                for rollout in rollouts
            ]
            if clue_values and all(value is not None for value in clue_values):
                seen = torch.stack([value[-1].reshape(-1) for value in clue_values])
                outcomes = torch.stack(
                    [
                        rollout.get(
                            ("next", group, "info", "communication_outcome_code")
                        )[-1].reshape(-1)[0]
                        for rollout in rollouts
                    ]
                )
                valid = (outcomes == 1) | (outcomes == 2) | (outcomes == 4)
                metrics["eval/communication/clue_coverage_denominator"] = valid.sum()
                if valid.any():
                    metrics["eval/communication/clue_seen"] = (
                        seen[valid].amax(-1).mean()
                    )
                    metrics["eval/communication/success_without_clue_fraction"] = (
                        ((outcomes[valid] == 1) & (seen[valid].amax(-1) == 0))
                        .float()
                        .mean()
                    )
                    for index, agent in enumerate(self.group_map[group]):
                        metrics[f"eval/communication/{agent}/clue_seen"] = seen[
                            valid, index
                        ].mean()
            choices = [
                rollout.get(
                    ("next", group, "info", "communication_first_choice_correct"), None
                )
                for rollout in rollouts
            ]
            if all(choice is not None for choice in choices):
                choices = torch.stack([choice[-1].float() for choice in choices])
                outcomes = torch.stack(
                    [
                        rollout.get(
                            ("next", group, "info", "communication_outcome_code")
                        )[-1]
                        for rollout in rollouts
                    ]
                )
                valid = outcomes != 3
                classified = (choices >= 0) & valid
                metrics["eval/communication/first_choice_coverage"] = (
                    classified.sum() / valid.sum().clamp_min(1)
                )
                metrics["eval/communication/first_choice_accuracy"] = (
                    choices[classified] == 1
                ).sum() / classified.sum().clamp_min(1)
                metrics["eval/communication/first_choice_correct_fraction"] = (
                    (choices == 1) & valid
                ).sum() / valid.sum().clamp_min(1)
        return metrics

    def _evaluation_metrics(self, rollouts):
        metrics = {}
        if not rollouts:
            return metrics
        if self.task_name in COMMUNICATION_SCENARIOS:
            metrics.update(self._communication_metrics(rollouts))
        # info_key -> (metric_name, cumulative)
        # cumulative=True: value is a running counter -> diffed per-step, with episode-reset masking
        # cumulative=False: value is already a per-step signal -> summed directly over the episode
        # "deaths" stays DEATHCOUNT-based so it is comparable with older runs
        info_metrics = {
            "DAMAGECOUNT": ("damage", True),
            "FRAGCOUNT": ("frags", True),
            "DEATHCOUNT": ("deaths", True),
            "just_died": ("death_events", False),
            "death_penalty": ("death_penalty", False),
            "individual_reward": ("individual_reward", False),
        }
        for group, agents in self.group_map.items():
            returns = torch.stack(
                [
                    self._get_reward(group, rollout).sum(0).squeeze(-1)
                    for rollout in rollouts
                ]
            )
            for agent_index, agent in enumerate(agents):
                self._log_min_mean_max(
                    metrics,
                    f"eval/{group}/reward/{agent}/episode_reward",
                    returns[:, agent_index],
                )

                for info_key, (metric_name, cumulative) in info_metrics.items():
                    values = []
                    for rollout in rollouts:
                        info = rollout.get(("next", group, "info"), None)
                        value = None if info is None else info.get(info_key, None)
                        if value is None:
                            break
                        if cumulative:
                            deltas = value[1:, agent_index] - value[:-1, agent_index]
                            reset = torch.zeros_like(deltas, dtype=torch.bool)
                            for reset_key in ("DAMAGECOUNT", "DEATHCOUNT"):
                                counter = info.get(reset_key, None)
                                if counter is not None:
                                    reset |= (
                                        counter[1:, agent_index]
                                        < counter[:-1, agent_index]
                                    )
                            values.append(
                                deltas.masked_fill(reset, 0).sum(dim=0).float().mean()
                            )
                        else:
                            values.append(
                                value[:, agent_index].float().sum(dim=0).mean()
                            )
                    if len(values) == len(rollouts):
                        self._log_min_mean_max(
                            metrics,
                            f"eval/{group}/combat/{agent}/{metric_name}",
                            torch.stack(values),
                        )

            # Logging for multi_duel (check multi_duel.cfg for explanation)
            los_values: dict[int, list[torch.Tensor]] = {0: [], 1: []}
            yaw_values: dict[int, list[torch.Tensor]] = {0: [], 1: []}
            aim_values: dict[int, list[torch.Tensor]] = {0: [], 1: []}
            for rollout in rollouts:
                info = rollout.get(("next", group, "info"), None)
                if info is None:
                    break
                needed = [info.get(f"USER{i}", None) for i in (54, 55, 57, 58, 59, 60)]
                if any(v is None for v in needed):
                    break
                alive0, alive1, los0, los1, yaw0, yaw1 = (
                    v[:, 0].reshape(-1) for v in needed
                )
                both_alive = (alive0 > 0) & (alive1 > 0)
                if int(both_alive.sum()) == 0:
                    continue
                for index, los, yaw in ((0, los0, yaw0), (1, los1, yaw1)):
                    yaw_deg = yaw[both_alive].float() / 1000.0
                    los_values[index].append(los[both_alive].float().mean())
                    yaw_values[index].append(yaw_deg.mean())
                    aim_values[index].append((yaw_deg < 10.0).float().mean())
            for agent_index, agent in enumerate(agents):
                if agent_index not in los_values or not los_values[agent_index]:
                    continue
                self._log_min_mean_max(
                    metrics,
                    f"eval/{group}/duel/{agent}/los_fraction",  # line of sight
                    torch.stack(los_values[agent_index]),
                )
                self._log_min_mean_max(
                    metrics,
                    f"eval/{group}/duel/{agent}/yaw_error_deg",
                    torch.stack(yaw_values[agent_index]),
                )
                self._log_min_mean_max(
                    metrics,
                    f"eval/{group}/duel/{agent}/aim_within_10deg_fraction",
                    torch.stack(aim_values[agent_index]),
                )

            if self.task_name in TAG_SCENARIOS:
                outcomes = []
                durations = []
                for rollout in rollouts:
                    info = rollout.get(("next", group, "info"), None)
                    if info is None or info.get("tag_outcome_code", None) is None:
                        continue
                    outcomes.append(info["tag_outcome_code"][-1, 0].reshape(-1)[0])
                    durations.append(info["tag_round_seconds"][-1, 0].reshape(-1)[0])
                if outcomes:
                    codes = torch.stack(outcomes)
                    valid = (codes == 1) | (codes == 2)
                    metrics["eval/tag/invalid_fraction"] = (~valid).float().mean()
                    if valid.any():
                        metrics["eval/tag/capture_rate"] = (
                            (codes[valid] == 1).float().mean()
                        )
                        metrics["eval/tag/prey_escape_rate"] = (
                            (codes[valid] == 2).float().mean()
                        )
                        metrics["eval/tag/round_seconds"] = torch.stack(durations)[
                            valid
                        ].mean()

            if self.task_name == "multi_duel_hide_and_seek":
                outcomes = []
                durations_seconds = []
                rocket_shots = []
                for rollout in rollouts:
                    info = rollout.get(("next", group, "info"), None)
                    outcome = (
                        None
                        if info is None
                        else info.get("hide_and_seek_outcome_code", None)
                    )
                    if outcome is None:
                        continue
                    terminal_codes = outcome[:, 0].reshape(outcome.shape[0], -1)[:, 0]
                    terminal_codes = terminal_codes[terminal_codes != 0]
                    if terminal_codes.numel() == 0:
                        continue
                    outcomes.append(int(terminal_codes[-1].item()))
                    durations_seconds.append(
                        float(rollout.shape[0] * self._skip_frames / self._ticrate)
                    )
                    shots = info.get("hide_and_seek_rocket_shots", None)
                    if shots is not None:
                        rocket_shots.append(shots[-1, 0].reshape(-1)[0].float())
                metrics.update(
                    {
                        f"eval/hide_and_seek/{key}": value
                        for key, value in hide_and_seek_success_metrics(
                            outcomes, durations_seconds
                        ).items()
                    }
                )
                if len(rocket_shots) == len(outcomes):
                    self._log_min_mean_max(
                        metrics,
                        "eval/hide_and_seek/diagnostics/shooter_rocket_shots",
                        torch.stack(rocket_shots),
                    )

        return metrics

    def log_evaluation(self, rollouts, total_frames: int, step: int, video_frames=None):
        self._env_steps = int(total_frames)
        self._engine_frames = self._env_steps * self._skip_frames
        result = super().log_evaluation(
            rollouts=rollouts,
            total_frames=total_frames,
            step=step,
            video_frames=None,
        )
        self.log(self._evaluation_metrics(rollouts), step=step)
        if video_frames and rollouts and self.loggers:
            video = torch.from_numpy(np.stack(video_frames)).permute(0, 3, 1, 2)
            video = video.to(torch.uint8).unsqueeze(0)
            for logger in self.loggers:
                if isinstance(logger, WandbLogger):
                    # Use the batch number so checkpoint resumes keep unique keys.
                    logger.log_video(
                        f"videos/episode_{step + 1:06d}",
                        video,
                        fps=self._ticrate / self._skip_frames,
                        commit=False,
                    )
                else:
                    even_video = video
                    for index in (-1, -2):
                        if even_video.shape[index] % 2:
                            even_video = even_video.index_select(
                                index, torch.arange(1, even_video.shape[index])
                            )
                    logger.log_video("eval_video", even_video, step=step)
        return result

    def log(self, dict_to_log: dict, step: int = None):
        payload = self._add_fps(dict_to_log)
        for logger in self.loggers:
            if isinstance(logger, WandbLogger):
                wandb_payload = {
                    **payload,
                    self.env_step_metric: float(self._env_steps),
                }
                logger.experiment.log(wandb_payload, commit=False)
            else:
                for key, value in payload.items():
                    logger.log_scalar(key.replace("/", "_"), value, step=step)
        self._pending_metrics = None


# BenchMARL builds (group, "advantage") as (*group_shape, 1), i.e.
# (batch, time, n_agents, 1), so the agent dimension is -2. Asserted at runtime in
# _enable_per_agent_advantage_normalization rather than trusted.
_ADVANTAGE_AGENT_DIM = -2


def _enable_per_agent_advantage_normalization(
    loss_module, group: str, n_agents: int
) -> None:
    """
    BenchMARL hardcodes `normalize_advantage=False` and doesn't expose it on the config,
    which deviates loss_obj from entropy bonus.

    `normalize_advantage_exclude_dims` (in TorchRL) is what we want, but it's not implemented in BenchMARL.
    The flag will be added in this PR: https://github.com/facebookresearch/BenchMARL/pull/256.
    """
    for attribute in ("normalize_advantage", "normalize_advantage_exclude_dims"):
        if not hasattr(loss_module, attribute):
            raise RuntimeError(
                f"{type(loss_module).__name__} has no {attribute!r}. Check TorchRL version"
            )

    loss_module.normalize_advantage = True
    loss_module.normalize_advantage_exclude_dims = (_ADVANTAGE_AGENT_DIM,)

    # check -2 is agent dimension
    advantage_key = loss_module.tensor_keys.advantage
    inner_forward = loss_module.forward
    state = {"verified": False}

    def forward(tensordict, *args, **kwargs):
        if not state["verified"]:
            advantage = tensordict.get(advantage_key, None)
            if advantage is None:
                raise RuntimeError(
                    f"[{group}] {advantage_key} absent before the loss forward"
                )
            shape = tuple(advantage.shape)
            if advantage.ndim < 3 or shape[-1] != 1 or shape[-2] != n_agents:
                raise RuntimeError(
                    f"[{group}] expected advantage of shape (..., {n_agents}, 1) so "
                    f"that dim {_ADVANTAGE_AGENT_DIM} holds agents, got {shape}."
                )
            print(
                f"[adv-norm] {group}: (advantage {shape}, agent dim {_ADVANTAGE_AGENT_DIM}, {n_agents} agents)",
                flush=True,
            )
            state["verified"] = True
        return inner_forward(tensordict, *args, **kwargs)

    loss_module.forward = forward


class VizdoomExperiment(Experiment):
    """
    Experiment subclass that injects structured W&B metadata:

    - job_type  : algorithm name
    - group     : "<environment>/<task>"
    - id / name : "<algo>_<task>_<N>agents_seed<S>_<timestamp>"

    and turns on per-agent advantage normalization.
    """

    def run(self):
        """
        Same as Experiment.run, except that a crash is recorded as such in W&B.

        BenchMARL's run() closes the experiment, and with it the wandb run, so
        a run that crashed halfway shows up as "finished" with a truncated
        history. Finish the wandb run with a non-zero exit code first.
        Replay buffers are already excluded from checkpoints through
        ExperimentConfig.exclude_buffer_from_checkpoint (--save_replay_buffer).
        """
        try:
            seed_everything(self.seed)
            torch.cuda.empty_cache()
            self._collection_loop()
        except BaseException:
            print("\n\nExperiment failed, marking the wandb run as failed\n\n")
            import wandb

            if wandb.run is not None:
                wandb.run.finish(exit_code=1)
            self.close()
            raise

    def _evaluation_loop(self):
        return streaming_evaluation(self)

    def close(self, finish_logger: bool = False):
        finish = self.logger.finish
        if not finish_logger:
            self.logger.finish = lambda: None
        try:
            super().close()
        finally:
            self.logger.finish = finish

    def _setup_algorithm(self):
        super()._setup_algorithm()
        for group, loss_module in self.losses.items():
            if hasattr(loss_module, "normalize_advantage"):
                _enable_per_agent_advantage_normalization(
                    loss_module, group, len(self.group_map[group])
                )

    def _setup_logger(self):
        num_agents = sum(len(v) for v in self.group_map.values())
        run_id = self.task.config.get("run_id")
        if run_id is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            run_id = (
                f"{self.algorithm_name}_{self.task_name}"
                f"_{num_agents}agents_seed{self.seed}_{timestamp}"
            )

        extra = {
            "job_type": self.algorithm_name,
            "group": self.task_name,
            "id": run_id,
            "name": run_id,
            "tags": list(self.task.config.get("wandb_tags", [])),
        }

        original = self.config.wandb_extra_kwargs
        self.config.wandb_extra_kwargs = {**original, **extra}
        try:
            hparams_kwargs = {
                "task_name": self.task_name,
                "algorithm_name": self.algorithm_name,
                "model_name": self.model_name,
                "critic_model_name": self.critic_model_name,
                "experiment_config": self.config.__dict__,
                "algorithm_config": self.algorithm_config.__dict__,
                "model_config": self.model_config.__dict__,
                "critic_model_config": self.critic_model_config.__dict__,
                "task_config": self.task.config,
                "continuous_actions": self.continuous_actions,
                "on_policy": self.on_policy,
                "environment_name": self.environment_name,
                "seed": self.seed,
            }
            self.logger = WandbLoggingWrapper(
                experiment_name=self.name,
                folder_name=str(self.folder_name),
                experiment_config=self.config,
                algorithm_name=self.algorithm_name,
                model_name=self.model_name,
                environment_name=self.environment_name,
                task_name=self.task_name,
                group_map=self.group_map,
                seed=self.seed,
                project_name=self.config.project_name,
                wandb_extra_kwargs={
                    **self.config.wandb_extra_kwargs,
                    "config": hparams_kwargs,
                },
                skip_frames=self.task.config.get("skip_frames", 1),
            )
            self.logger._ticrate = max(1, int(self.task.config.get("ticrate", 35)))
            self.logger._collection_profile = lambda: self.collector.last_profile
            self.logger.log_hparams(**hparams_kwargs)
        finally:
            self.config.wandb_extra_kwargs = original

    def _setup_collector(self):
        self.policy = self.algorithm.get_policy_for_collection()
        self.group_policies = {}
        for group in self.group_map.keys():
            group_policy = self.policy.select_subsequence(out_keys=[(group, "action")])
            assert len(group_policy) == 1
            self.group_policies[group] = group_policy[0]

        if len(self.group_map) != 1:
            raise ValueError("The custom RolloutWorker supports only one agent group")
        group_name = next(iter(self.group_map.keys()))
        n_agents = len(self.group_map[group_name])
        rollout_worker_kwargs = dict(
            policy=self.policy,
            action_spec=self.test_env.input_spec[
                "full_action_spec", group_name, "action"
            ],
            group_name=group_name,
            n_agents=n_agents,
            frames_per_batch=self.config.collected_frames_per_batch(self.on_policy),
            num_envs=int(self.config.n_envs_per_worker(self.on_policy)),
            sampling_device=self.config.sampling_device,
            seed=self.seed,
            parallel_collection=bool(getattr(self.config, "parallel_collection", True)),
            double_buffer=bool(self.task.config.get("double_buffer", True)),
            collect_state=False,
        )

        def env_builder(seed, env_instance_index):
            return self.task.build_parallel_env(
                seed=seed,
                env_instance_index=self.task.env_instance_index(env_instance_index),
                enable_video=False,
            )

        rollout_worker = RolloutWorker(
            env_builder=env_builder,
            **rollout_worker_kwargs,
        )
        self.collector = rollout_worker


_OBS_SCALE = 1.0 / 255.0


def _normalize_byte_observations(model):
    obs_keys = [
        key
        for key in model.in_keys
        if (key[-1] if isinstance(key, tuple) else key) in ("observation", "state")
    ]
    if not obs_keys:
        return model

    inner_forward = model._forward

    def _forward(tensordict, *args, **kwargs):
        for key in obs_keys:
            obs = tensordict.get(key, None)
            if obs is not None and obs.dtype == torch.uint8:
                tensordict.set(key, obs.mul(_OBS_SCALE))
        return inner_forward(tensordict, *args, **kwargs)

    model._forward = _forward
    return model


class ByteObsCnnConfig(CnnConfig):
    def get_model(self, *args, **kwargs):
        return _normalize_byte_observations(super().get_model(*args, **kwargs))


def build_model_config(scenario):
    config_class = {
        "simple_tag_audio": AudioVisualCnnConfig,
        "simple_communication": TextVisualCnnConfig,
        "simple_no_communication": TextVisualCnnConfig,
    }.get(scenario, ByteObsCnnConfig)
    return config_class(
        cnn_num_cells=[32, 64, 64],
        cnn_kernel_sizes=[8, 4, 3],
        cnn_strides=[4, 2, 1],
        cnn_paddings=[0, 0, 0],
        cnn_activation_class=nn.ReLU,
        mlp_num_cells=[512],
        mlp_layer_class=nn.Linear,
        mlp_activation_class=nn.ReLU,
    )


class AHWCToTensor(ObservationTransform):
    """
    Keep AHWC layout, convert to float tensor
    """

    def __init__(
        self,
        key=("agent", "observation"),
        dtype: torch.dtype | None = None,
    ):
        super().__init__(in_keys=[key], out_keys=[key])
        self.key = key
        self.dtype = dtype if dtype is not None else torch.float32

    def _apply_transform(self, obs: torch.Tensor) -> torch.Tensor:
        if not isinstance(obs, torch.Tensor):
            obs = torch.as_tensor(obs)
        obs = obs.div(255).to(self.dtype)
        if obs.ndim not in (3, 4):
            raise ValueError(f"{self.key} must be 3D/4D AHWC, got {tuple(obs.shape)}")
        return obs

    def transform_observation_spec(self, obs_spec: Composite) -> Composite:
        leaf = obs_spec[self.key]
        obs_spec[self.key] = UnboundedContinuous(
            shape=leaf.shape,
            device=leaf.device,
            dtype=self.dtype,
        )
        return obs_spec

    def _reset(
        self, tensordict: TensorDictBase, tensordict_reset: TensorDictBase
    ) -> TensorDictBase:
        with _set_missing_tolerance(self, True):
            tensordict_reset = self._call(tensordict_reset)
        return tensordict_reset


class VizdoomTask(TaskClass):
    @staticmethod
    def render_callback(experiment, env, data):
        frame = TaskClass.render_callback(experiment, env, data)
        if (
            experiment.task.config["scenario"] in COMMUNICATION_SCENARIOS
            and frame is not None
        ):
            return render_communication_frame(frame, data, experiment.group_map)
        return frame

    def __init__(self, config: dict[str, Any]):
        super().__init__(name=config["scenario"], config=config)
        self._next_env_instance_index = 0
        scenario_path = (
            Path(__file__).resolve().parents[2]
            / "scenarios"
            / f"{config['scenario']}.cfg"
        )
        self.action_buttons = discover_buttons(str(scenario_path))
        # --continuous_actions opts binary-only scenarios into the per-button Box
        self._continuous_actions = bool(config.get("continuous_actions", False)) or any(
            vzd.is_delta_button(button) for button in self.action_buttons
        )

    @staticmethod
    def env_name() -> str:
        return "vizdoom"

    def _env_instance_base_port(self, env_instance_index: int) -> int:
        base_port = int(self.config.get("base_port", DEFAULT_BASE_UDP_PORT))
        span = max(SLOT_PORT_STRIDE, 65535 - base_port - SLOT_PORT_STRIDE)
        return base_port + (int(env_instance_index) * SLOT_PORT_STRIDE) % span

    def _allocate_env_instance_index(self) -> int:
        env_instance_index = self._next_env_instance_index
        self._next_env_instance_index += 1
        return env_instance_index

    def env_instance_index(self, env_instance_offset: int) -> int:
        return ENV_INSTANCE_INDEX_BASE + int(env_instance_offset)

    def build_parallel_env(
        self,
        seed: int,
        env_instance_index: int = 0,
        enable_video: Optional[bool] = None,
        async_mode: Optional[bool] = None,
    ):
        cfg = self.config
        base_port = self._env_instance_base_port(env_instance_index)
        # Optional evaluation overrides (held-out cfg/wad under the same scenario identity, chat timing, delivery interventions)
        # Training omits them
        eval_overrides = {
            key: cfg[key]
            for key in (
                "chat_cooldown_tics",
                "delivery",
                "delivery_seed",
                "observer_info",
            )
            if cfg.get(key) is not None
        }
        return make(
            scenario=cfg["scenario"],
            config_file=cfg.get("config_file"),
            **eval_overrides,
            num_agents=cfg["num_agents"],
            resolution=cfg["resolution"],
            timeout=cfg.get("timeout"),
            skip_frames=cfg["skip_frames"],
            frame_stack=cfg["frame_stack"],
            async_mode=cfg["async_mode"],
            render_mode=cfg["render_mode"],
            host_address=cfg.get("host_address", "127.0.0.1"),
            port=base_port,
            slot_index=env_instance_index,
            netmode=cfg["netmode"],
            ticrate=cfg["ticrate"],
            seed=seed,
            enable_video=cfg["enable_video"] if enable_video is None else enable_video,
            video_fps=cfg["video_fps"],
            verbose=cfg.get("verbose", False),
            daemon=cfg["daemon"],
            available_buttons=self.action_buttons,
            communication=cfg.get("communication", True),
            reward_kwargs=cfg.get("reward_kwargs"),
            chat_tokens=cfg.get("chat_tokens"),
            vector_obs=cfg.get("vector_obs", False),
            reward_mode=cfg.get("reward_mode", "individual"),
            shared_reward_agg=cfg.get("shared_reward_agg", "sum"),
            continuous_actions=cfg.get("continuous_actions", False),
        )

    def _build_training_env(self, seed: int, env_instance_index: int):
        cfg = self.config
        env = PettingZooWrapper(
            env=self.build_parallel_env(
                seed=seed, env_instance_index=env_instance_index, enable_video=False
            ),
            group_map=MarlGroupMapType.ALL_IN_ONE_GROUP,
            return_state=False,
        )
        group_name = next(iter(env.group_map.keys()))
        selected_keys = [(group_name, "observation"), (group_name, "info")]
        # "vector" comes from VectorStateObservationWrapper (--vector_obs)
        modalities = [
            key
            for key in ("audio", "notifications", "features", "vector")
            if (group_name, "observation", key) in env.observation_spec.keys(True, True)
        ]
        transforms = []
        if modalities:
            # PettingZooWrapper nests the entire Gym Dict under observation.
            transforms.extend(
                [
                    RenameTransform(
                        [(group_name, "observation")], [(group_name, "modalities")]
                    ),
                    RenameTransform(
                        [
                            (group_name, "modalities", key)
                            for key in ("observation", *modalities)
                        ],
                        [(group_name, key) for key in ("observation", *modalities)],
                    ),
                ]
            )
            selected_keys.extend((group_name, key) for key in modalities)
        transforms.append(SelectTransform(*selected_keys))
        if not modalities:
            transforms.append(AHWCToTensor(key=(group_name, "observation")))
        transforms.append(RemoveEmptySpecs())
        env = TransformedEnv(env, Compose(*transforms))
        env = env.to(cfg.get("sampling_device", "cpu"))
        return env

    def get_env_fun(
        self, num_envs: int, continuous_actions: bool, seed: int | None, device=None
    ):
        def _make():
            env_instance_index = self._allocate_env_instance_index()
            return self._build_training_env(
                seed=seed, env_instance_index=env_instance_index
            )

        return _make

    def action_spec(self, env: EnvBase) -> Composite:
        return env.action_spec

    def observation_spec(self, env: EnvBase) -> Composite:
        spec = env.observation_spec.clone()
        group_map = self.group_map(env)
        assert group_map is not None
        for group in group_map:
            for key in list(spec[group].keys()):
                if key not in (
                    "observation",
                    "audio",
                    "notifications",
                    "features",
                    "vector",
                ):
                    del spec[group, key]
        return spec

    def action_mask_spec(self, env: EnvBase) -> Optional[Composite]:
        return getattr(env, "action_mask_spec", None)

    def info_spec(self, env: EnvBase) -> Optional[Composite]:
        return getattr(env, "info_spec", None)

    def state_spec(self, env: EnvBase) -> Optional[Composite]:
        return None

    def group_map(self, env=None):
        """
        Return a dict group_map (group_name -> [agent_names]).
        BenchMARL calls this with the env; use its computed map if available.
        Fallback to ALL_IN_ONE_GROUP as we only have 1 group. Use ONE_GROUP_PER_AGENT otherwise.
        """
        # Try to use the env's own group_map (already a dict on PettingZooWrapper)
        if env is not None:
            gm = getattr(env, "group_map", None)
            if isinstance(gm, dict) and gm:
                return gm
            # Fallback: build one-group-per-agent from possible_agents if present
            agents = getattr(env, "possible_agents", None)
            if agents:
                return MarlGroupMapType.ALL_IN_ONE_GROUP.get_group_map(list(agents))

        # Last-resort fallback using config’s num_agents
        n = int(self.config.get("num_agents", 2))
        agents = [f"agent_{i}" for i in range(n)]
        return MarlGroupMapType.ALL_IN_ONE_GROUP.get_group_map(agents)

    def has_render(self, env: EnvBase) -> bool:
        return hasattr(env, "render")

    def max_steps(self, env: EnvBase) -> int:
        # Agent steps from the scenario cfg (or --max_episode_steps). Kept separate
        # from "timeout", which make() forwards to the engine in tics. An explicit
        # timeout override (e.g. held-out evaluation) keeps the tic-based rule below.
        episode_steps = self.config.get("max_episode_steps")
        if episode_steps is not None and self.config.get("timeout") is None:
            return int(episode_steps)
        if self.config["scenario"] in (*TAG_SCENARIOS, *COMMUNICATION_SCENARIOS):
            # Timeout is in engine tics; evaluation counts policy decisions.
            default = {
                "simple_communication": 700,
                "simple_no_communication": 700,
            }.get(self.config["scenario"], 4235)
            timeout = int(self.config.get("timeout", default))
            skip = max(1, int(self.config.get("skip_frames", 1)))
            return (timeout + skip - 1) // skip
        return int(self.config.get("timeout", 1000))

    def supports_continuous_actions(self) -> bool:
        return self._continuous_actions

    def supports_discrete_actions(self) -> bool:
        return not self._continuous_actions


# ----------------- Script entry -----------------
ALGOS: dict[str, Any] = {
    "mappo": MappoConfig,
    "ippo": IppoConfig,
    "qmix": QmixConfig,
    "masac": MasacConfig,
}

# Communication scenarios keep movement and messaging as two categorical heads.
FACTORIZED_ALGOS: dict[str, Any] = {
    "mappo": FactorizedMappoConfig,
    "ippo": FactorizedIppoConfig,
}


def override_config(config, overrides) -> Any:
    valid_fields = {field.name for field in fields(type(config))}
    for key, value in overrides.items():
        if value is not None and key in valid_fields:
            setattr(config, key, value)
    return config


def scenario_episode_steps(scenario: str, skip_frames: int) -> Optional[int]:
    """
    Agent steps in one episode, from the scenario's episode_timeout (in tics).
    BenchMARL caps evaluation rollouts at Task.max_steps by default.
    """
    cfg_path = Path(__file__).parent.parent.parent / "scenarios" / f"{scenario}.cfg"
    if not cfg_path.exists():
        return None
    for line in cfg_path.read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip().replace("_", "").lower() == "episodetimeout":
            tics = int(value.split("#")[0].strip())
            return -(-tics // max(1, skip_frames))
    return None


def override_algo_config(args):
    config_class = ALGOS[args.algo]
    if args.scenario in COMMUNICATION_SCENARIOS:
        config_class = FACTORIZED_ALGOS[args.algo]
    algo_cfg = config_class.get_from_yaml()

    ppo_overrides = {
        "share_param_critic": args.share_critic_params,
        "clip_epsilon": args.clip_eps,
        "entropy_coef": args.entropy_coef,
        # Ignored unless the factorized policy is in use.
        "message_entropy_coef": args.message_entropy_coef,
        # Remove the informer motor mask when the scenario lets the speaker move (in simple_no_communication).
        "informer_can_move": args.scenario in NO_CHAT_SCENARIOS,
        "critic_coef": args.vf_coef,
        "loss_critic_type": "l2",
        "lmbda": args.gae_lambda,
        "scale_mapping": "biased_softplus_1.0",
        "use_tanh_normal": True,
        # Chunk batch (full rollout image GAE can OOM)
        "minibatch_advantage": True,
    }

    algo_overrides = {
        "mappo": ppo_overrides,
        "ippo": ppo_overrides,
        "qmix": {},
        "masac": {
            "share_param_critic": args.share_critic_params,
            "scale_mapping": "biased_softplus_1.0",
            "use_tanh_normal": True,
        },
    }

    return override_config(algo_cfg, algo_overrides[args.algo])


def override_experiment_config(args, on_policy: bool, on_policy_minibatch_size: int):
    overrides = {
        "sampling_device": args.sampling_device,
        "train_device": args.train_device,
        "buffer_device": args.buffer_device,
        "share_policy_params": args.share_policy_params,
        "parallel_collection": args.parallel_collection,
        "max_n_frames": int(args.total_steps),
        "gamma": args.gamma,
        "lr": args.lr,
        # eval / logging / ckpts
        "evaluation": args.evaluation,
        "render": args.evaluation and args.enable_video,
        "evaluation_interval": args.rollout_steps * args.evaluation_interval_iters,
        "evaluation_episodes": args.evaluation_episodes,
        "loggers": ["wandb"],
        "project_name": "benchmarl-vizdoom",
        "checkpoint_interval": args.rollout_steps * args.checkpoint_every,
        "checkpoint_at_end": True,
        "exclude_buffer_from_checkpoint": not args.save_replay_buffer,
    }

    if on_policy:
        overrides.update(
            {
                "on_policy_collected_frames_per_batch": args.rollout_steps,
                "on_policy_n_envs_per_worker": args.num_envs,
                "on_policy_n_minibatch_iters": args.num_epochs,
                "on_policy_minibatch_size": on_policy_minibatch_size,
            }
        )
    else:
        overrides.update(
            {
                "off_policy_collected_frames_per_batch": args.rollout_steps,
                "off_policy_n_envs_per_worker": args.num_envs,
                "off_policy_n_optimizer_steps": args.optimizer_steps,
                "off_policy_train_batch_size": args.batch_size,
                "off_policy_memory_size": args.off_policy_memory_size,
            }
        )

    return overrides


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
    root_path = Path(__file__).parent.parent.parent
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


def build_bot_eval_config(args) -> BotEvalConfig:
    return BotEvalConfig(
        scenario=args.bot_eval_scenario or args.scenario,
        scenario_config=args.bot_eval_scenario_config,
        resolution=args.resolution,
        skip_frames=args.skip_frames,
        episode_timeout=args.bot_eval_episode_timeout,
        num_bots=args.bot_eval_num_bots,
        require_deathmatch=not args.bot_eval_allow_non_deathmatch,
        ticrate=args.ticrate,
        respawn_delay=TRAINING_RESPAWN_DELAY,
        interval_episodes=args.bot_eval_interval_episodes,
        screening_valid_episodes=args.bot_eval_screening_episodes,
        screening_max_attempts=args.bot_eval_screening_max_attempts,
        final_valid_episodes=args.bot_eval_final_episodes,
        final_max_attempts=args.bot_eval_final_max_attempts,
        seed=args.bot_eval_seed,
        video_dir=args.bot_eval_video_dir,
        video_fps=args.video_fps,
    )


if __name__ == "__main__":
    main()
