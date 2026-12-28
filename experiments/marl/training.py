import time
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
from benchmarl.experiment import Experiment
from benchmarl.experiment.logger import Logger
from benchmarl.models import CnnConfig
from benchmarl.utils import seed_everything
from tensordict import TensorDictBase
from torch import nn
from torchrl.data import Composite
from torchrl.data.tensor_specs import UnboundedContinuous
from torchrl.envs import Compose, EnvBase, RemoveEmptySpecs, TransformedEnv
from torchrl.envs.libs.pettingzoo import MarlGroupMapType, PettingZooWrapper
from torchrl.envs.transforms import ObservationTransform, RenameTransform
from torchrl.envs.transforms.utils import _set_missing_tolerance
from torchrl.record.loggers.wandb import WandbLogger

import vizdoom as vzd
from experiments.marl.envs import COMMUNICATION_SCENARIOS, NO_CHAT_SCENARIOS, make
from experiments.marl.envs.wrappers.rewards import CommunicationRewardWrapper
from vizdoom.pettingzoo_wrapper.core.utils import discover_buttons

from .audio_visual_models import AudioVisualCnnConfig
from .bot_eval_types import TRAINING_RESPAWN_DELAY, BotEvalConfig
from .communication_diagnostics import render_communication_frame
from .communication_eval_wrapper import CommunicationEvalWrapper
from .factorized_policy import FactorizedIppoConfig, FactorizedMappoConfig
from .hide_and_seek_metrics import INVALID_OUTCOME, hide_and_seek_success_metrics
from .rollout_worker import RolloutWorker
from .streaming_evaluation import streaming_evaluation
from .text_visual_models import TextVisualCnnConfig


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_BASE_UDP_PORT = 40300
SLOT_PORT_STRIDE = 100
ENV_INSTANCE_INDEX_BASE = 100
TAG_SCENARIOS = ("simple_tag", "simple_tag_audio")


def _scenario_cfg_path(scenario: str) -> Path:
    packaged = Path(vzd.scenarios_path) / f"{scenario}.cfg"
    if packaged.is_file():
        return packaged
    return REPO_ROOT / "scenarios" / f"{scenario}.cfg"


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
                metrics.update(self._hide_and_seek_metrics(group, rollouts))

        return metrics

    def _hide_and_seek_metrics(self, group, rollouts):
        metrics = {}
        outcomes = []
        durations_seconds = []
        invalid = 0
        rocket_shots = []
        for rollout in rollouts:
            info = rollout.get(("next", group, "info"), None)
            outcome = (
                None if info is None else info.get("hide_and_seek_outcome_code", None)
            )
            if outcome is None:
                continue
            terminal_codes = outcome[:, 0].reshape(outcome.shape[0], -1)[:, 0]
            terminal_codes = terminal_codes[terminal_codes != 0]
            if terminal_codes.numel() == 0:
                continue
            code = int(terminal_codes[-1].item())
            if code == INVALID_OUTCOME:
                invalid += 1
                continue
            outcomes.append(code)
            durations_seconds.append(
                float(rollout.shape[0] * self._skip_frames / self._ticrate)
            )
            shots = info.get("hide_and_seek_rocket_shots", None)
            if shots is not None:
                rocket_shots.append(shots[-1, 0].reshape(-1)[0].float())
        total = invalid + len(outcomes)
        if total:
            metrics["eval/hide_and_seek/invalid_fraction"] = invalid / total
        if not outcomes:
            return metrics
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
            Path(config["config_file"])
            if config.get("config_file")
            else _scenario_cfg_path(config["scenario"])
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
        async_mode: Optional[bool] = None,
    ):
        cfg = self.config
        scenario = cfg["scenario"]
        base_port = self._env_instance_base_port(env_instance_index)
        use_async = cfg["async_mode"] if async_mode is None else async_mode

        apply_scenario_wrapper = True
        wrapper_kwargs: Optional[dict[str, Any]] = None
        wrappers = None

        if scenario in COMMUNICATION_SCENARIOS:
            comm_enabled = (
                False
                if scenario in NO_CHAT_SCENARIOS
                else bool(cfg.get("communication", True))
            )
            delivery = cfg.get("delivery")
            observer_info = bool(cfg.get("observer_info", False))
            reward_kwargs = dict(cfg.get("reward_kwargs") or {})
            chat_kwargs: dict[str, Any] = {
                "communication": comm_enabled,
                "chat_tokens": cfg.get("chat_tokens"),
            }
            if cfg.get("chat_cooldown_tics") is not None:
                chat_kwargs["chat_cooldown_tics"] = cfg["chat_cooldown_tics"]

            if (delivery is not None and delivery != "natural") or observer_info:
                # Replace the stock channel with the paper causal-intervention wrapper once.
                apply_scenario_wrapper = False
                eval_kwargs = dict(chat_kwargs)
                eval_kwargs["delivery"] = "natural" if delivery is None else delivery
                eval_kwargs["delivery_seed"] = cfg.get("delivery_seed")
                eval_kwargs["observer_info"] = observer_info
                wrappers = [
                    lambda raw, _ek=eval_kwargs, _rk=reward_kwargs: CommunicationRewardWrapper(
                        CommunicationEvalWrapper(raw, **_ek),
                        **_rk,
                    )
                ]
            else:
                wrapper_kwargs = {
                    **chat_kwargs,
                    "reward_kwargs": reward_kwargs,
                }

        return make(
            scenario=scenario,
            config_file=cfg.get("config_file"),
            num_agents=cfg["num_agents"],
            resolution=cfg["resolution"],
            timeout=cfg.get("timeout"),
            skip_frames=cfg["skip_frames"],
            frame_stack=cfg["frame_stack"],
            async_mode=use_async,
            render_mode=cfg["render_mode"],
            host_address=cfg.get("host_address", "127.0.0.1"),
            port=base_port,
            slot_index=env_instance_index,
            netmode=cfg["netmode"],
            ticrate=cfg["ticrate"],
            seed=seed,
            verbose=cfg.get("verbose", False),
            daemon=cfg["daemon"],
            available_buttons=self.action_buttons,
            apply_scenario_wrapper=apply_scenario_wrapper,
            wrapper_kwargs=wrapper_kwargs,
            wrappers=wrappers,
            vector_obs=cfg.get("vector_obs", False),
            reward_mode=cfg.get("reward_mode", "individual"),
            shared_reward_agg=cfg.get("shared_reward_agg", "sum"),
            continuous_actions=cfg.get("continuous_actions", False),
        )

    def _build_training_env(self, seed: int, env_instance_index: int):
        cfg = self.config
        env = PettingZooWrapper(
            env=self.build_parallel_env(
                seed=seed, env_instance_index=env_instance_index
            ),
            group_map=MarlGroupMapType.ALL_IN_ONE_GROUP,
            return_state=False,
        )
        group_name = next(iter(env.group_map.keys()))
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
        else:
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
        raw_timeout = self.config.get("timeout")
        if self.config["scenario"] in (*TAG_SCENARIOS, *COMMUNICATION_SCENARIOS):
            # Timeout is in engine tics; evaluation counts policy decisions.
            default = {
                "simple_communication": 700,
                "simple_no_communication": 700,
            }.get(self.config["scenario"], 4235)
            timeout = int(default if raw_timeout is None else raw_timeout)
            skip = max(1, int(self.config.get("skip_frames", 1)))
            return (timeout + skip - 1) // skip
        return int(1000 if raw_timeout is None else raw_timeout)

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
    cfg_path = _scenario_cfg_path(scenario)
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
