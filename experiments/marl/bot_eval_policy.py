from __future__ import annotations

import atexit
import importlib
import os
import pickle
import shutil
import tempfile
from collections import deque
from pathlib import Path
from typing import Any

import numpy as np


TRAINING_SCRIPT_MODULE = "experiments.marl.training"
RELOAD_PORT_BASE = 30000
RELOAD_PORT_STRIDE = 200
RELOAD_PORT_SLOTS = 85
_RELOAD_SAVE_FOLDER: Path | None = None

_MOVED_MARL_MODULES = frozenset(
    {
        "audio_visual_models",
        "bot_eval_callback",
        "bot_eval_duel",
        "bot_eval_policy",
        "bot_eval_types",
        "communication_diagnostics",
        "factorized_policy",
        "hide_and_seek_metrics",
        "human_policy_duel",
        "oracle_base",
        "oracle_health_gathering",
        "rollout_worker",
        "streaming_evaluation",
        "text_visual_models",
        "video_recorder",
    }
)
_TRAINER_CLASSES = frozenset(
    {
        "AHWCToTensor",
        "ByteObsCnnConfig",
        "VizdoomExperiment",
        "VizdoomTask",
        "WandbLoggingWrapper",
    }
)
_LEGACY_SCENARIO_ALIASES = {
    "simple_communication_mobile": "simple_no_communication",
}
_RENAMED_CORE_MODULES = {
    "audio": "modalities.audio",
    "vector": "modalities.vector",
    "rewards": "wrappers.rewards",
    "common": "wrappers.common",
    "audio_observations": "modalities.audio",
    "base_env_common": "core.base_env",
    "base_pettingzoo_env": "core.parallel_env",
    "communication": "modalities.communication",
    "info_wrappers": "wrappers.common",
    "reward_wrappers": "wrappers.rewards",
    "utils": "core.utils",
    "vector_obs": "modalities.vector",
}


def _policy_device(policy: Any) -> str:
    try:
        return str(next(policy.parameters()).device)
    except (AttributeError, StopIteration):
        return "cpu"


class TorchRLPolicyAdapter:
    """Adapt a BenchMARL/TorchRL group policy to one raw DoomGame player's unstacked RGB or RGB/audio fields.

    Packed RGB/audio checkpoints are incompatible with separate-field policies.
    """

    def __init__(
        self,
        policy: Any,
        *,
        group_name: str,
        agent_index: int = 0,
        agent_count: int = 1,
        frame_stack: int = 1,
        device: str = "cpu",
    ) -> None:
        if agent_index < 0 or agent_index >= agent_count:
            raise ValueError("agent_index must be within agent_count")
        self.policy = policy
        self.group_name = group_name
        self.agent_index = int(agent_index)
        self.agent_count = int(agent_count)
        self.frame_stack = int(frame_stack)
        self.device = device
        self._frames: dict[str, deque[np.ndarray]] = {}
        # Logits of the last act() call (categorical policies only), for entropy diagnostics
        self.last_logits: np.ndarray | None = None

    @classmethod
    def from_experiment(
        cls,
        experiment: Any,
        group_name: str,
        agent_index: int = 0,
        device: str | None = None,
    ) -> TorchRLPolicyAdapter:
        policy = experiment.group_policies[group_name]
        agent_count = len(experiment.group_map[group_name])
        if device is None:
            device = _policy_device(policy)
        return cls(
            policy,
            group_name=group_name,
            agent_index=agent_index,
            agent_count=agent_count,
            frame_stack=int(experiment.task.config.get("frame_stack", 1)),
            device=device,
        )

    def reset(self, seed: int | None = None) -> None:
        self._frames.clear()
        reset = getattr(self.policy, "reset", None)
        if callable(reset):
            reset(seed)

    def act(
        self,
        observation: np.ndarray | dict[str, np.ndarray],
        deterministic: bool = True,
    ):
        import torch
        from tensordict import TensorDict
        from torchrl.envs.utils import ExplorationType, set_exploration_type

        fields = (
            observation
            if isinstance(observation, dict)
            else {"observation": observation}
        )
        if isinstance(observation, dict) and set(fields) != {"observation", "audio"}:
            raise ValueError("expected separate observation/audio fields")
        if self._frames and set(fields) != set(self._frames):
            raise ValueError("observation fields changed without reset")
        for field, value in fields.items():
            obs = np.asarray(value)
            if obs.ndim != 3:
                raise ValueError(f"expected HWC {field}, got {tuple(obs.shape)}")
            channels = 2 if field == "audio" else 3
            if isinstance(observation, dict) and obs.shape[-1] != channels:
                raise ValueError(
                    f"expected unstacked HWC {field} with {channels} channels, got {tuple(obs.shape)}"
                )
        td = TensorDict({}, batch_size=[1], device=self.device)
        for field, value in fields.items():
            obs = np.asarray(value).copy()
            frames = self._frames.setdefault(field, deque(maxlen=self.frame_stack))
            if not frames:
                frames.extend([obs] * self.frame_stack)
            else:
                frames.append(obs)
            obs = np.concatenate(frames, axis=-1)
            obs_tensor = (
                torch.as_tensor(obs, dtype=torch.float32, device=self.device) / 255.0
            )
            group_obs = torch.zeros(
                (1, self.agent_count, *obs.shape),
                dtype=torch.float32,
                device=self.device,
            )
            group_obs[:, self.agent_index] = obs_tensor
            td.set((self.group_name, field), group_obs)

        exploration = (
            ExplorationType.DETERMINISTIC if deterministic else ExplorationType.RANDOM
        )
        with torch.no_grad(), set_exploration_type(exploration):
            output = self.policy(td)
        logits = output.get((self.group_name, "logits"), None)
        if logits is not None and logits.ndim >= 2:
            self.last_logits = logits[0, self.agent_index].detach().cpu().numpy()
        action = output.get((self.group_name, "action"))
        if action is None:
            raise RuntimeError(
                f"policy did not produce {(self.group_name, 'action')!r}"
            )
        if action.ndim >= 3:
            action = action[0, self.agent_index]
        elif action.ndim >= 2:
            action = action[0, self.agent_index]
        return action.detach().cpu().numpy().reshape(-1).tolist()

    def last_entropy(self) -> float | None:
        """Entropy (nats) of the categorical distribution behind the last act() call."""
        if self.last_logits is None:
            return None
        logits = self.last_logits.astype(np.float64)
        logits = logits - logits.max()
        probabilities = np.exp(logits)
        probabilities /= probabilities.sum()
        return float(-(probabilities * np.log(probabilities + 1e-12)).sum())


def _remap_legacy_class(module: str, name: str) -> tuple[str, str]:
    """Map legacy pre-refactor module paths onto their experiments.marl homes."""
    if module == "paper_repro":
        return "experiments", name
    if module.startswith("paper_repro."):
        return "experiments." + module[len("paper_repro.") :], name
    if module in ("__main__", "__mp_main__") and name in _TRAINER_CLASSES:
        return TRAINING_SCRIPT_MODULE, name
    if module == "examples.python.pettingzoo_learning" and name in _TRAINER_CLASSES:
        return TRAINING_SCRIPT_MODULE, name
    for package in ("vizdoom.pettingzoo_wrapper", "pettingzoo_wrapper"):
        if module == package:
            if name == "make":
                return "experiments.marl.envs", name
            if name == "VizdoomParallelEnv":
                return "vizdoom.pettingzoo_wrapper.core.parallel_env", name
        prefix = package + "."
        if module.startswith(prefix):
            sub = module[len(prefix) :]
            if sub in {"duel_validity_eval", "hide_and_seek_validity", "eval_utils"}:
                return f"experiments.{sub}", name
            if sub in _MOVED_MARL_MODULES:
                return f"experiments.marl.{sub}", name
            sub = _RENAMED_CORE_MODULES.get(sub, sub)
            if sub.split(".", 1)[0] in {"modalities", "wrappers", "scenarios"}:
                return f"experiments.marl.envs.{sub}", name
            return f"vizdoom.pettingzoo_wrapper.{sub}", name
    return module, name


class _CompatUnpickler(pickle.Unpickler):
    """Scoped unpickler that remaps known moved paper classes for trusted config.pkl files."""

    def find_class(self, module: str, name: str):
        target_module, target_name = _remap_legacy_class(module, name)
        if target_module != module:
            mod = importlib.import_module(target_module)
            return getattr(mod, target_name)
        return super().find_class(module, name)


def _load_config_records(config_file: Path):
    """Load the 8 independent BenchMARL pickle records with fresh unpicklers."""
    records = []
    with config_file.open("rb") as f:
        for _ in range(8):
            records.append(_CompatUnpickler(f).load())
    return tuple(records)


def _resolve_config_file(checkpoint: Path) -> Path:
    sibling = checkpoint.parent / "config.pkl"
    if sibling.is_file():
        return sibling
    experiment_config = checkpoint.parent.parent / "config.pkl"
    if experiment_config.is_file():
        return experiment_config
    raise ValueError(
        f"config.pkl missing in {checkpoint.parent} or {checkpoint.parent.parent}"
    )


def _normalize_loaded_task(task: Any, task_config: dict[str, Any]) -> dict[str, Any]:
    """Normalize unpickled task config before Experiment constructs any environments."""
    cfg = dict(task_config) if task_config is not None else {}
    scenario = cfg.get("scenario")
    if isinstance(scenario, str) and scenario in _LEGACY_SCENARIO_ALIASES:
        cfg["_source_scenario"] = scenario
        cfg["scenario"] = _LEGACY_SCENARIO_ALIASES[scenario]
        if hasattr(task, "name"):
            task.name = cfg["scenario"]
    cfg["base_port"] = reload_base_port()
    cfg["sampling_device"] = "cpu"
    task.config = cfg
    if not hasattr(task, "_next_env_instance_index"):
        task._next_env_instance_index = 0
    return cfg


def reload_base_port(pid: int | None = None) -> int:
    """UDP base port for the envs created by a checkpoint reload."""
    pid = os.getpid() if pid is None else int(pid)
    return RELOAD_PORT_BASE + (pid % RELOAD_PORT_SLOTS) * RELOAD_PORT_STRIDE


def _reload_save_folder() -> Path:
    global _RELOAD_SAVE_FOLDER
    if _RELOAD_SAVE_FOLDER is None or not _RELOAD_SAVE_FOLDER.is_dir():
        _RELOAD_SAVE_FOLDER = Path(tempfile.mkdtemp(prefix="benchmarl_reload_"))
        atexit.register(shutil.rmtree, str(_RELOAD_SAVE_FOLDER), True)
    return _RELOAD_SAVE_FOLDER


RELOAD_EXPERIMENT_PATCH: dict[str, Any] = {
    "collect_with_grad": True,
    "on_policy_n_envs_per_worker": 1,
    "off_policy_n_envs_per_worker": 1,
    "sampling_device": "cpu",
    "train_device": "cpu",
    "buffer_device": "cpu",
    "restore_map_location": "cpu",
    "loggers": [],
    "evaluation": False,
    "render": False,
}


def load_bot_eval_experiment(checkpoint_path: str | Path):
    """Reload a BenchMARL experiment from a trusted paper checkpoint for evaluation."""
    from benchmarl.experiment import Experiment

    from experiments.eval_utils import close_env

    checkpoint = Path(checkpoint_path).resolve()
    config_file = _resolve_config_file(checkpoint)
    (
        task,
        task_config,
        algorithm_config,
        model_config,
        seed,
        experiment_config,
        critic_model_config,
        callbacks,
    ) = _load_config_records(config_file)
    _normalize_loaded_task(task, task_config)
    experiment_config.restore_file = str(checkpoint)
    patch = dict(RELOAD_EXPERIMENT_PATCH, save_folder=str(_reload_save_folder()))
    for key, value in patch.items():
        if not hasattr(experiment_config, key):
            raise ValueError(f"Experiment config does not have attribute {key}")
        setattr(experiment_config, key, value)

    created_envs: list[Any] = []
    original_get_env_fun = task.get_env_fun

    def _tracked_get_env_fun(*args, **kwargs):
        maker = original_get_env_fun(*args, **kwargs)

        def _wrapped_maker():
            env = maker()
            created_envs.append(env)
            return env

        return _wrapped_maker

    task.get_env_fun = _tracked_get_env_fun
    try:
        experiment = Experiment(
            task=task,
            algorithm_config=algorithm_config,
            model_config=model_config,
            seed=seed,
            config=experiment_config,
            callbacks=callbacks,
            critic_model_config=critic_model_config,
        )
    except BaseException:
        for env in created_envs:
            try:
                close_env(env)
            except Exception:
                pass
        raise
    finally:
        task.get_env_fun = original_get_env_fun

    print(f"\nReloaded experiment {experiment.name} from {checkpoint}.")
    return experiment
