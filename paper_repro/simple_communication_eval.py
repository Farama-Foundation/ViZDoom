"""Post-training evaluation suite for `simple_communication` checkpoints.

Separately answers, for a cohort of independently trained chat runs:

* performance: first-choice success against the balanced 0.5 reference;
* communication quality: what each anonymous symbol encodes
  (``P(message|secret)``, ``I(secret; message)``) and whether the mover
  conditions its choice on it (``P(choice|message)``, ``I(message; choice)``);
* necessity: natural-minus-intervention deltas under ``silence``, ``swap`` and
  seeded ``random`` delivery (the policy still chooses and "sends", with the
  normal cooldown; only the delivered chat line changes). ``blocked`` disables
  the channel and is reported as an observation-distribution shift only;
* generalization: one-factor-at-a-time held-out geometry, visual, clue
  rendering, temporal and protocol variants;
* cross-play: every ordered speaker x mover pairing, raw and after a
  calibration-only identity/swap alignment chosen on a disjoint split.

Every episode runs on a fixed secret x torch-layout fixture
(`scenarios/simple_communication_eval`), so each reported condition is exactly
balanced over the four cells. Equal ViZDoom seeds do not give paired episodes:
multiplayer map changes continue engine RNG streams, so conditions are compared
as independent samples, never episode by episode.

Artifacts in ``--output-dir``: ``config.json``, ``episodes*.jsonl`` (the
authoritative, resumable log), ``summary.json`` and ``report.md`` (both rebuilt
from the episode logs), optional audit videos, and an optional W&B evaluation
run that only presents the local results.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
import warnings
from collections import Counter, defaultdict
from contextlib import ExitStack, redirect_stdout
from dataclasses import dataclass
from pathlib import Path

import torch
from torchrl.envs.utils import ExplorationType, set_exploration_type

from vizdoom.pettingzoo_wrapper.communication import (
    FEATURE_ROLE_INFORMER,
    FEATURE_ROLE_OPERATOR,
    MOTOR_BUTTONS,
)
from vizdoom.pettingzoo_wrapper.communication_diagnostics import (
    CommunicationTrace,
    render_communication_frame,
)

from .eval_utils import (
    append_jsonl,
    atomic_write_json,
    atomic_write_text,
    close_reloaded_experiment,
    make_env,
    open_video_writer,
    rate,
    read_jsonl,
    resolve_checkpoint,
    seed_everything,
    stratified_bootstrap,
)


SCENARIO = "simple_communication"
NOCHAT_SCENARIO_ALIASES = frozenset(
    {"simple_no_communication", "simple_communication_mobile"}
)
SUPPORTED_SCENARIOS = frozenset({SCENARIO, *NOCHAT_SCENARIO_ALIASES})
SCENARIO_FIXTURE_DIRS = {
    "simple_communication": "simple_communication_eval",
    "simple_no_communication": "simple_communication_mobile_eval",
    "simple_communication_mobile": "simple_communication_mobile_eval",
}
FIXTURE_DIR = "simple_communication_eval"
COLORS = {1: "RED", 2: "GREEN"}
MODES = ("deterministic", "stochastic")
SELFPLAY_CONDITIONS = ("natural", "blocked", "silence", "swap", "random")
CONTROL_CONDITIONS = ("random_mover",)
CAUSAL_CONDITIONS = ("silence", "swap", "random")
DELIVERY = {"natural": "natural", "silence": "silence", "swap": "swap"}
DELIVERY["random"] = "random"
VALID_OUTCOMES = (1, 2, 4)
# Runtime variants reuse the in-distribution fixtures with task overrides.
RUNTIME_VARIANTS = {
    "temporal_cooldown_short": ("temporal", {"chat_cooldown_tics": 18}),
    "temporal_cooldown_long": ("temporal", {"chat_cooldown_tics": 70}),
    "temporal_skip_2": ("temporal", {"skip_frames": 2}),
    "temporal_skip_6": ("temporal", {"skip_frames": 6}),
    "temporal_horizon_short": ("temporal", {"timeout": 350}),
    "temporal_horizon_long": ("temporal", {"timeout": 1400}),
    "protocol_silence": ("protocol", {"delivery": "silence"}),
    "protocol_swap": ("protocol", {"delivery": "swap"}),
    "protocol_random": ("protocol", {"delivery": "random"}),
}
CROSSPLAY_ALIGNMENTS = ("raw", "calibrated")
MAPPINGS = ("identity", "swap")
CHANCE = 0.5
# Keys that must match before two checkpoints may be composed role-wise.
COMPATIBILITY_KEYS = (
    "scenario",
    "num_agents",
    "resolution",
    "skip_frames",
    "frame_stack",
    "chat_tokens",
    "communication",
)


# --------------------------------------------------------------------- cohort


@dataclass(frozen=True)
class RunSpec:
    name: str
    experiment: str
    checkpoint: str | None = None
    seed: int | None = None
    wandb_run_id: str | None = None


def load_cohort(sources):
    """Runs from a JSON manifest or from experiment/checkpoint paths.

    Manifest: ``{"checkpoint_rule": "final", "runs": [{"name", "experiment",
    "checkpoint"?, "seed"?, "wandb_run_id"?}], "controls": [...]}``.
    Relative paths are resolved against the manifest's directory.
    """
    runs, controls, meta = [], [], {"checkpoint_rule": "final"}
    for source in sources:
        path = Path(source).expanduser()
        if path.suffix == ".json" and path.is_file():
            manifest = json.loads(path.read_text())
            meta["checkpoint_rule"] = manifest.get("checkpoint_rule", "final")
            if meta["checkpoint_rule"] != "final":
                raise ValueError("only the declared 'final' checkpoint rule exists")
            meta["manifest"] = str(path.resolve())
            for key, target in (("runs", runs), ("controls", controls)):
                for entry in manifest.get(key, []):
                    target.append(_run_spec(entry, path.parent))
        else:
            runs.append(RunSpec(name=path.name, experiment=str(path.resolve())))
    names = [run.name for run in runs + controls]
    if not runs:
        raise ValueError("the cohort has no runs")
    if len(set(names)) != len(names):
        raise ValueError(f"run names must be unique: {names}")
    return runs, controls, meta


def _run_spec(entry, base):
    def resolved(value):
        if value is None:
            return None
        value = Path(value).expanduser()
        return str((value if value.is_absolute() else base / value).resolve())

    return RunSpec(
        name=str(entry["name"]),
        experiment=resolved(entry["experiment"]),
        checkpoint=resolved(entry.get("checkpoint")),
        seed=entry.get("seed"),
        wandb_run_id=entry.get("wandb_run_id"),
    )


def _canonical_scenario(name):
    return "simple_no_communication" if name in NOCHAT_SCENARIO_ALIASES else name


def check_compatible(config_a, config_b, meta_a, meta_b):
    """Raise unless two checkpoints can be composed informer/operator-wise."""
    problems = [
        key
        for key in COMPATIBILITY_KEYS
        if key != "scenario"
        and _canonical(config_a.get(key)) != _canonical(config_b.get(key))
    ]
    if _canonical_scenario(config_a.get("scenario")) != _canonical_scenario(
        config_b.get("scenario")
    ):
        problems.append("scenario")
    problems += [key for key in meta_a if meta_a[key] != meta_b.get(key)]
    if config_a.get("scenario") not in SUPPORTED_SCENARIOS:
        problems.append(f"unsupported scenario: {config_a.get('scenario')}")
    if meta_a.get("is_rnn") or meta_b.get("is_rnn"):
        problems.append("recurrent policies are not supported for composition")
    if problems:
        raise ValueError(f"incompatible checkpoints: {sorted(set(problems))}")


def _canonical(value):
    return list(value) if isinstance(value, tuple) else value


# ------------------------------------------------------------------- policies


def role_rows(td, group):
    """Boolean informer and operator masks from the policy's own features."""
    features = td.get((group, "features"))
    return (
        features[..., FEATURE_ROLE_INFORMER] > 0.5,
        features[..., FEATURE_ROLE_OPERATOR] > 0.5,
    )


class RoleComposedPolicy:
    """Informer rows from ``speaker``, operator rows from ``mover``.

    Each policy sees its own clone of the input, so neither can mutate what the
    other reads. Only the sampled action is combined; the role masks inside
    each policy still apply, because both run on the untouched features.
    """

    def __init__(self, speaker, mover, group):
        self.speaker = speaker
        self.mover = mover
        self.group = group

    def __call__(self, td):
        key = (self.group, "action")
        speaker_action = self.speaker(td.clone()).get(key)
        mover_action = self.mover(td.clone()).get(key)
        informer, operator = role_rows(td, self.group)
        if not bool((informer ^ operator).all()):
            raise ValueError("every agent needs exactly one speaker/mover role")
        mask = informer.reshape(*informer.shape, *[1] * (speaker_action.dim() - 1))
        action = torch.where(mask, speaker_action, mover_action)
        return td.empty().set(key, action)


class UniformMoverPolicy:
    """Control: learned informer, uniformly random operator motor, silence."""

    def __init__(self, policy, group):
        self.policy = policy
        self.group = group

    def __call__(self, td):
        key = (self.group, "action")
        action = self.policy(td.clone()).get(key).clone()
        _, operator = role_rows(td, self.group)
        random_motor = torch.randint(
            0, len(MOTOR_BUTTONS), operator.shape, device=action.device
        )
        action[..., 0] = torch.where(operator, random_motor, action[..., 0])
        action[..., 1] = torch.where(
            operator, torch.zeros_like(action[..., 1]), action[..., 1]
        )
        return td.empty().set(key, action)


# ----------------------------------------------------------------- scheduling


def load_fixtures(scenarios_dir, fixture_dir=FIXTURE_DIR):
    """Map variant -> (family, overrides, cells) from the generated manifest."""
    manifest_path = Path(scenarios_dir) / fixture_dir / "variants.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(
            f"{manifest_path} is missing: run "
            "DoomGen/examples/benchmark/simple_communication_eval_assets.py "
            "and `make -j`"
        )
    manifest = json.loads(manifest_path.read_text())
    variants = {}
    for name, entry in manifest["variants"].items():
        cells = entry["cells"]
        if sorted((c["secret"], c["slot0_color"]) for c in cells) != [
            (1, 1),
            (1, 2),
            (2, 1),
            (2, 2),
        ]:
            raise ValueError(f"variant {name} is not a balanced 2x2 cell set")
        for cell in cells:
            cell["path"] = str(manifest_path.parent / cell["cfg"])
        variants[name] = {"family": entry["family"], "overrides": {}, "cells": cells}
    if "in_distribution" not in variants:
        raise ValueError("fixtures must include in_distribution")
    for name, (family, overrides) in RUNTIME_VARIANTS.items():
        variants[name] = {
            "family": family,
            "overrides": dict(overrides),
            "cells": variants["in_distribution"]["cells"],
        }
    return variants


def episodes_per_cell(episodes, cells=4):
    """Balanced cells need a multiple of the cell count."""
    if episodes <= 0 or episodes % cells:
        raise ValueError(f"episodes must be a positive multiple of {cells}")
    return episodes // cells


def build_work_units(
    *,
    suites,
    runs,
    controls,
    variants,
    modes,
    conditions,
    episodes,
    calibration_episodes,
    generalization_variants=None,
):
    """Every (block) of episodes the requested suites need, in run order.

    A block is one pairing x variant x condition x mode x split x cell.
    Calibration blocks come before cross-play test blocks.
    """
    names = [run.name for run in runs]
    units = []

    def add(suite, speaker, mover, variant, condition, mode, split, count):
        per_cell = episodes_per_cell(count, len(variants[variant]["cells"]))
        for cell in variants[variant]["cells"]:
            units.append(
                {
                    "suite": suite,
                    "speaker": speaker,
                    "mover": mover,
                    "variant": variant,
                    "family": variants[variant]["family"],
                    "condition": condition,
                    "mode": mode,
                    "split": split,
                    "cell": cell["cell"],
                    "episodes": per_cell,
                }
            )

    for mode in modes:
        if "selfplay" in suites:
            for name in names:
                for condition in conditions:
                    add(
                        "selfplay",
                        name,
                        name,
                        "in_distribution",
                        condition,
                        mode,
                        "test",
                        episodes,
                    )
            for control in controls:
                add(
                    "selfplay",
                    control.name,
                    control.name,
                    "in_distribution",
                    "natural",
                    mode,
                    "test",
                    episodes,
                )
        if "generalization" in suites:
            chosen = generalization_variants or [
                name for name in variants if name != "in_distribution"
            ]
            for name in names:
                if "selfplay" not in suites or "natural" not in conditions:
                    # In-distribution reference for deltas and retained ratios;
                    # same keys as the self-play natural block, never duplicated.
                    add(
                        "selfplay",
                        name,
                        name,
                        "in_distribution",
                        "natural",
                        mode,
                        "test",
                        episodes,
                    )
                for variant in chosen:
                    add(
                        "generalization",
                        name,
                        name,
                        variant,
                        "natural",
                        mode,
                        "test",
                        episodes,
                    )
        if "crossplay" in suites:
            for name in names:
                add(
                    "crossplay",
                    name,
                    name,
                    "in_distribution",
                    "natural",
                    mode,
                    "calibration",
                    calibration_episodes,
                )
    if "crossplay" in suites:
        for mode in modes:
            for speaker in names:
                for mover in names:
                    for alignment in CROSSPLAY_ALIGNMENTS:
                        add(
                            "crossplay",
                            speaker,
                            mover,
                            "in_distribution",
                            alignment,
                            mode,
                            "test",
                            episodes,
                        )
    return units


def unit_key(unit):
    return "|".join(
        str(unit[k])
        for k in (
            "suite",
            "speaker",
            "mover",
            "variant",
            "condition",
            "mode",
            "split",
            "cell",
        )
    )


def episode_key(unit, index):
    return f"{unit_key(unit)}|{index}"


def stable_seed(base, *parts):
    digest = hashlib.sha256("|".join(map(str, (base, *parts))).encode()).digest()
    return int.from_bytes(digest[:4], "little") & 0x7FFFFFFF


def shard_units(units, shard):
    if shard is None:
        return units
    index, count = shard
    return [unit for position, unit in enumerate(units) if position % count == index]


# -------------------------------------------------------------------- metrics


def entropy(counts):
    total = sum(counts.values())
    return (
        -sum((n / total) * math.log2(n / total) for n in counts.values() if n)
        if total
        else None
    )


def mutual_information(pairs):
    """Plug-in ``I(A; B)`` in bits from a ``Counter`` of ``(a, b)`` pairs."""
    total = sum(pairs.values())
    if not total:
        return None
    left, right = Counter(), Counter()
    for (a, b), n in pairs.items():
        left[a] += n
        right[b] += n
    return sum(
        (n / total) * math.log2(n * total / (left[a] * right[b]))
        for (a, b), n in pairs.items()
        if n
    )


def conditional_table(pairs):
    """``{condition: {outcome: P(outcome|condition), "n": count}}``."""
    grouped = defaultdict(Counter)
    for (given, outcome), n in pairs.items():
        grouped[given][outcome] += n
    table = {}
    for given in sorted(grouped, key=str):
        total = sum(grouped[given].values())
        table[str(given)] = {
            "n": total,
            **{str(k): v / total for k, v in sorted(grouped[given].items(), key=str)},
        }
    return table


def consistency(pairs, exclude=()):
    """Mean over conditions of the modal conditional probability."""
    grouped = defaultdict(Counter)
    for (given, outcome), n in pairs.items():
        if given not in exclude:
            grouped[given][outcome] += n
    values = [max(c.values()) / sum(c.values()) for c in grouped.values() if c]
    return sum(values) / len(values) if values else None


def valid_rows(rows):
    return [
        row
        for row in rows
        if row.get("outcome_code") in VALID_OUTCOMES and not row.get("fixture_mismatch")
    ]


def success_rate(rows):
    valid = valid_rows(rows)
    if not valid:
        return None
    return sum(row["outcome_code"] == 1 for row in valid) / len(valid)


def first_choice_accuracy(rows):
    classified = [row for row in valid_rows(rows) if _classified(row)]
    if not classified:
        return None
    return sum(row["first_choice_correct"] == 1 for row in classified) / len(classified)


def _classified(row):
    return (
        row.get("first_choice_made") == 1
        and row.get("first_choice_ambiguous") == 0
        and row.get("first_choice_correct") in (0, 1)
    )


def _mean(values):
    values = [v for v in values if v is not None]
    return {
        "mean": sum(values) / len(values) if values else None,
        "denominator": len(values),
    }


def correct_slot(row):
    """Torch slot holding the secret colour, or None without layout data."""
    slot0_color = row.get("slot0_color")
    if slot0_color not in (1, 2) or row.get("secret") not in (1, 2):
        return None
    return 0 if slot0_color == row["secret"] else 1


def summarize(rows):
    """Task, signalling and listening metrics with explicit denominators.

    Symbols are anonymous, so both referents are measured: the secret colour
    and the torch slot holding it (the speaker also sees the torches and may
    name a position rather than a colour).
    """
    valid = valid_rows(rows)
    classified = [row for row in valid if _classified(row)]
    n = len(valid)
    by_outcome = Counter(row["outcome_code"] for row in valid)
    signal = Counter((row["secret"], row["first_intended_message"]) for row in valid)
    delivered_signal = Counter(
        (row["secret"], row["first_delivered_message"]) for row in valid
    )
    listen = Counter(
        (row["listened_message"], row["choice_color"]) for row in classified
    )
    slot_signal = Counter(
        (correct_slot(row), row["first_intended_message"])
        for row in valid
        if correct_slot(row) is not None
    )
    slot_listen = Counter(
        (row["listened_message"], row["choice_slot"])
        for row in classified
        if row.get("choice_slot") in (0, 1)
    )
    usage = Counter(row["first_intended_message"] for row in valid)
    summary = {
        "episodes": len(rows),
        "valid_episodes": n,
        "invalid_episodes": len(rows) - n,
        "fixture_mismatch_episodes": sum(bool(r.get("fixture_mismatch")) for r in rows),
        "task": {
            "success": rate(by_outcome[1], n),
            "wrong_choice": rate(by_outcome[4], n),
            "timeout": rate(by_outcome[2], n),
            "first_choice_coverage": rate(
                sum(row.get("first_choice_made") == 1 for row in valid), n
            ),
            "first_choice_accuracy": rate(
                sum(row["first_choice_correct"] == 1 for row in classified),
                len(classified),
            ),
            "return": _mean(row.get("return") for row in valid),
            "decision_seconds": _mean(row.get("decision_seconds") for row in valid),
            "steps": _mean(row.get("steps") for row in valid),
            "chance_reference": CHANCE,
        },
        "signalling": {
            "p_message_given_secret": conditional_table(signal),
            "p_delivered_given_secret": conditional_table(delivered_signal),
            "symbol_usage": {str(k): v for k, v in sorted(usage.items())},
            "symbol_entropy_bits": entropy(usage),
            "speaker_consistency": consistency(signal),
            "mi_secret_message_bits": mutual_information(signal),
            "mi_secret_delivered_bits": mutual_information(delivered_signal),
            "p_message_given_correct_slot": conditional_table(slot_signal),
            "speaker_slot_consistency": consistency(slot_signal),
            "mi_slot_message_bits": mutual_information(slot_signal),
            "predecision_message": rate(
                sum(bool(row.get("predecision_message")) for row in valid), n
            ),
            "denominator": n,
        },
        "listening": {
            "p_choice_given_message": conditional_table(listen),
            "listener_consistency": consistency(listen),
            "mi_message_choice_bits": mutual_information(listen),
            "p_choice_slot_given_message": conditional_table(slot_listen),
            "listener_slot_consistency": consistency(slot_listen),
            "mi_message_choice_slot_bits": mutual_information(slot_listen),
            "denominator": len(classified),
            "message_semantics": (
                "first pre-decision delivered symbol (0 = none heard before the "
                "choice); choice is the pressed colour, choice_slot its torch slot"
            ),
        },
        "success_by": {},
    }
    for field in ("secret", "listened_message", "slot0_color", "cell"):
        grouped = defaultdict(list)
        for row in valid:
            grouped[row.get(field)].append(row["outcome_code"] == 1)
        summary["success_by"][field] = {
            str(k): rate(sum(v), len(v)) for k, v in sorted(grouped.items(), key=str)
        }
    return summary


def speaker_table(rows):
    """(secret, slot-0 colour) -> first intended non-silent symbol counts.

    Conditioning on the whole secret x layout cell covers colour-naming and
    position-naming lexicons alike (calibration input).
    """
    table = Counter()
    for row in valid_rows(rows):
        if row["first_intended_message"] > 0:
            cell = (row["secret"], row.get("slot0_color"))
            table[cell, row["first_intended_message"]] += 1
    return table


def choose_mapping(speaker_counts, listener_convention_counts):
    """Pick identity or swap aligning speaker A's lexicon to mover B's.

    Mover B was trained with speaker B, so B's own secret->symbol convention is
    the lexicon B's mover understands. Score each mapping by the expected
    agreement ``sum_s sum_m P_A(m|s) P_B(map(m)|s)``; ties keep identity.
    Uses calibration episodes only; test outcomes never enter.
    """

    def conditional(counts):
        totals = Counter()
        for (secret, _), n in counts.items():
            totals[secret] += n
        return {key: n / totals[key[0]] for key, n in counts.items() if totals[key[0]]}

    p_a, p_b = conditional(speaker_counts), conditional(listener_convention_counts)
    scores = {}
    for mapping in MAPPINGS:
        score = 0.0
        for (secret, symbol), probability in p_a.items():
            mapped = symbol if mapping == "identity" else 3 - symbol
            score += probability * p_b.get((secret, mapped), 0.0)
        scores[mapping] = score
    chosen = "swap" if scores["swap"] > scores["identity"] else "identity"
    return chosen, scores


def causal_deltas(rows_by_run, conditions=CAUSAL_CONDITIONS + ("blocked",), **kw):
    """Natural-minus-intervention success/accuracy with run-stratified CIs."""
    result = {}
    for condition in conditions:
        entry = {}
        for metric, function in (
            ("success", success_rate),
            ("first_choice_accuracy", first_choice_accuracy),
        ):
            strata = {}
            point = []
            for run, by_condition in rows_by_run.items():
                natural = by_condition.get("natural", [])
                other = by_condition.get(condition, [])
                a, b = function(natural), function(other)
                if a is None or b is None:
                    continue
                point.append(a - b)
                strata[(run, "natural")] = natural
                strata[(run, condition)] = other

            def statistic(sample, runs=tuple(r for r, _ in strata)):
                deltas = []
                for run in dict.fromkeys(runs):
                    a = function(sample[(run, "natural")])
                    b = function(sample[(run, condition)])
                    if a is not None and b is not None:
                        deltas.append(a - b)
                return sum(deltas) / len(deltas) if deltas else None

            entry[metric] = {
                "delta": sum(point) / len(point) if point else None,
                "runs": len(point),
                "bootstrap95": list(stratified_bootstrap(strata, statistic, **kw)),
            }
        entry["interpretation"] = (
            "observation-distribution shift (channel unavailable), not a "
            "semantics test"
            if condition == "blocked"
            else "semantics-changing delivery intervention; channel, traffic and "
            "cooldown unchanged"
        )
        result[condition] = entry
    return result


def crossplay_matrix(cell_rates, names, *, resamples=2000, seed=0):
    """Diagonal/off-diagonal means, marginals, worst partner, run bootstrap."""
    matrix = {s: {m: cell_rates.get((s, m)) for m in names} for s in names}

    def means(indices):
        diagonal, off = [], []
        for i in indices:
            for j in indices:
                value = cell_rates.get((names[i], names[j]))
                if value is None:
                    continue
                (diagonal if i == j else off).append(value)
        return (
            sum(diagonal) / len(diagonal) if diagonal else None,
            sum(off) / len(off) if off else None,
        )

    diagonal, off_diagonal = means(range(len(names)))
    speaker_marginal = {
        s: _mean(matrix[s][m] for m in names if m != s)["mean"] for s in names
    }
    mover_marginal = {
        m: _mean(matrix[s][m] for s in names if s != m)["mean"] for m in names
    }
    worst = {
        s: min(
            ((matrix[s][m], m) for m in names if m != s and matrix[s][m] is not None),
            default=(None, None),
        )
        for s in names
    }
    boot = {"diagonal": [], "off_diagonal": [], "gap": []}
    if len(names) > 1:
        import numpy as np

        rng = np.random.default_rng(seed)
        for _ in range(resamples):
            sample = rng.integers(0, len(names), len(names))
            d, o = means(sample)
            if d is not None and o is not None:
                boot["diagonal"].append(d)
                boot["off_diagonal"].append(o)
                boot["gap"].append(d - o)
    intervals = {}
    for key, values in boot.items():
        if values:
            import numpy as np

            intervals[key] = [float(v) for v in np.quantile(values, [0.025, 0.975])]
        else:
            intervals[key] = [None, None]
    return {
        "matrix": matrix,
        "diagonal_mean": diagonal,
        "off_diagonal_mean": off_diagonal,
        "gap": (
            None
            if diagonal is None or off_diagonal is None
            else diagonal - off_diagonal
        ),
        "run_bootstrap95": intervals,
        "speaker_marginal": speaker_marginal,
        "mover_marginal": mover_marginal,
        "worst_partner": {
            s: {"success": w[0], "mover": w[1]} for s, w in worst.items()
        },
    }


# ----------------------------------------------------------------- rollouts


def _info(td, group, name):
    value = td.get((group, "info", name), None)
    if value is None:
        return None
    return [float(v) for v in value.detach().cpu().reshape(-1).tolist()]


def run_episode(env, policy, groups, max_steps, video=None, trace=None, device="cpu"):
    """One episode; returns observer-only facts about the first choice."""
    group = next(iter(groups))
    policy_device = torch.device(device)
    td = env.reset()
    if video is not None:
        video.append_data(render_communication_frame(env.render(), td, groups))
    if trace is not None:
        trace.reset(td)
    informer, _ = role_rows(td, group)
    informer = informer.reshape(-1).tolist()
    informer_index = informer.index(True) if any(informer) else 0
    total_return = 0.0
    decision_seconds = None
    last = td
    done = False
    steps = 0
    for steps in range(1, max_steps + 1):
        policy_in = td.to(policy_device) if policy_device.type != "cpu" else td
        action_out = policy(policy_in)
        if policy_device.type != "cpu":
            action_out = action_out.to("cpu")
        td.update(action_out)
        transition = env.step(td)
        next_td = transition["next"]
        if trace is not None:
            trace.step(td, next_td, steps)
        if video is not None:
            video.append_data(render_communication_frame(env.render(), next_td, groups))
        reward = next_td[group, "reward"].detach().cpu().reshape(-1)
        total_return += float(reward.mean())
        made = _info(next_td, group, "communication_first_choice_made")
        if decision_seconds is None and made and max(made) == 1:
            seconds = _info(next_td, group, "communication_round_seconds")
            decision_seconds = max(seconds) if seconds else None
        last = next_td
        done = any(next_td.get(key).any().item() for key in env.done_keys)
        if done:
            break
        td = env.step_mdp(transition)

    def team(name, reducer=max, default=-1):
        values = _info(last, group, name)
        return reducer(values) if values else default

    def local(name, default=-1):
        values = _info(last, group, name)
        return values[informer_index] if values else default

    outcome = int(team("communication_outcome_code"))
    if not done or outcome not in (1, 2, 3, 4):
        outcome = 3
    made = int(team("communication_first_choice_made"))
    pressed = int(team("USER45", default=0))
    slot0 = int(team("communication_slot0_color"))
    message_seconds = local("communication_first_message_seconds")
    delivered = int(local("communication_first_delivered_message", 0))
    predecision = message_seconds >= 0 and (
        decision_seconds is None or message_seconds < decision_seconds
    )
    result = {
        "steps": steps,
        "step_limit_reached": not done,
        "outcome_code": outcome,
        "return": total_return,
        "first_choice_made": made,
        "first_choice_correct": int(team("communication_first_choice_correct")),
        "first_choice_ambiguous": int(team("communication_first_choice_ambiguous")),
        "choice_color": pressed if made == 1 and pressed in COLORS else None,
        "choice_slot": (
            (0 if pressed == slot0 else 1) if made == 1 and pressed in COLORS else None
        ),
        "decision_seconds": decision_seconds,
        "observed_secret": int(team("communication_secret")),
        "observed_slot0_color": slot0,
        "informer_index": informer_index,
        "first_intended_message": int(local("communication_first_intended_message", 0)),
        "first_delivered_message": delivered,
        "first_message_seconds": message_seconds,
        "predecision_message": bool(predecision),
        "listened_message": delivered if predecision else 0,
        "messages_sent": team("communication_messages_sent", sum, None),
        "messages_delivered": team("communication_messages_delivered", sum, None),
    }
    if trace is not None:
        trace.finish(steps, outcome, not done)
        result["trace"] = trace.events
    return result


class Evaluator:
    """Runs work units; experiments are reloaded lazily and cached."""

    def __init__(
        self, runs, output_dir, *, seed, video_dir=None, trace=False, device="cpu"
    ):
        self.specs = {run.name: run for run in runs}
        self.output_dir = Path(output_dir)
        self.seed = seed
        self.video_dir = Path(video_dir) if video_dir else None
        self.trace = trace
        self.device = str(device)
        self._experiments = {}
        self._configs = {}
        self.checkpoints = {}

    def experiment(self, name):
        if name not in self._experiments:
            from vizdoom.pettingzoo_wrapper.bot_eval_policy import (
                load_bot_eval_experiment,
            )

            spec = self.specs[name]
            checkpoint = resolve_checkpoint(spec.checkpoint or spec.experiment)
            experiment = load_bot_eval_experiment(checkpoint)
            config = dict(experiment.task.config)
            if config.get("scenario") not in SUPPORTED_SCENARIOS:
                close_reloaded_experiment(experiment)
                raise ValueError(
                    f"{name} has unsupported scenario {config.get('scenario')!r}"
                )
            if experiment.model_config.is_rnn:
                close_reloaded_experiment(experiment)
                raise ValueError(f"{name}: recurrent policies are not supported")
            experiment.policy.to(self.device).eval().requires_grad_(False)
            self._experiments[name] = experiment
            self._configs[name] = config
            self.checkpoints[name] = str(checkpoint)
        return self._experiments[name]

    def metadata(self, name):
        experiment = self.experiment(name)
        return {
            "model": type(experiment.model_config).__name__,
            "algorithm": type(experiment.algorithm_config).__name__,
            "is_rnn": bool(experiment.model_config.is_rnn),
            "group_map": {k: list(v) for k, v in experiment.group_map.items()},
        }

    def policy(self, unit, mapping=None):
        speaker = self.experiment(unit["speaker"])
        group = next(iter(speaker.group_map))
        if unit["speaker"] != unit["mover"]:
            mover = self.experiment(unit["mover"])
            check_compatible(
                self._configs[unit["speaker"]],
                self._configs[unit["mover"]],
                self.metadata(unit["speaker"]),
                self.metadata(unit["mover"]),
            )
            return RoleComposedPolicy(speaker.policy, mover.policy, group), group
        if unit["condition"] == "random_mover":
            return UniformMoverPolicy(speaker.policy, group), group
        return speaker.policy, group

    def task_config(self, unit, variants, cell, mapping):
        config = dict(self._configs[unit["speaker"]])
        config.update(
            sampling_device="cpu",
            enable_video=False,
            config_file=cell["path"],
            observer_info=True,
            delivery_seed=stable_seed(self.seed, unit_key(unit), "delivery"),
        )
        condition = unit["condition"]
        if condition == "blocked":
            config["communication"] = False
        elif condition in DELIVERY:
            config["delivery"] = DELIVERY[condition]
        elif condition == "calibrated":
            config["delivery"] = "swap" if mapping == "swap" else "natural"
        # Variant overrides last: protocol variants run under the natural
        # condition and must keep their own delivery transform.
        config.update(variants[unit["variant"]]["overrides"])
        if self.video_dir is not None:
            config["render_mode"] = "rgb_array"
        timeout = config.get("timeout")
        config["timeout"] = 700 if timeout is None else int(timeout)
        return config

    def run_unit(self, unit, variants, path, done_keys, mapping=None):
        cell = next(
            c for c in variants[unit["variant"]]["cells"] if c["cell"] == unit["cell"]
        )
        pending = [
            index
            for index in range(unit["episodes"])
            if episode_key(unit, index) not in done_keys
        ]
        if not pending:
            return 0
        speaker = self.experiment(unit["speaker"])
        policy, _ = self.policy(unit, mapping)
        config = self.task_config(unit, variants, cell, mapping)
        skip_frames = int(config.get("skip_frames", 1))
        max_steps = (config["timeout"] + skip_frames - 1) // skip_frames
        original = speaker.task.config
        exploration = (
            ExplorationType.DETERMINISTIC
            if unit["mode"] == "deterministic"
            else ExplorationType.RANDOM
        )
        audited = (
            self.video_dir is not None
            and unit["suite"] == "selfplay"
            and unit["cell"].endswith("_s1_l1")
        )
        try:
            speaker.task.config = config
            env_seed = stable_seed(self.seed, unit_key(unit), "env")
            scenario_label = config.get("scenario", SCENARIO)
            with ExitStack() as stack, torch.no_grad(), set_exploration_type(
                exploration
            ):
                env = make_env(speaker, env_seed, stack, label=scenario_label)
                for index in pending:
                    key = episode_key(unit, index)
                    seed_everything(stable_seed(self.seed, key))
                    row = None
                    with ExitStack() as video_stack:
                        video = None
                        video_dir = self.video_dir
                        if audited and index == 0 and video_dir is not None:
                            video_dir.mkdir(parents=True, exist_ok=True)
                            video_path = video_dir / (
                                unit_key(unit).replace("|", "__") + ".mp4"
                            )
                            video = open_video_writer(
                                video_path, 35 / skip_frames, video_stack
                            )
                        trace = (
                            CommunicationTrace(
                                speaker.group_map, config.get("chat_tokens")
                            )
                            if self.trace and audited and index == 0
                            else None
                        )
                        facts = run_episode(
                            env,
                            policy,
                            speaker.group_map,
                            max_steps,
                            video=video,
                            trace=trace,
                            device=self.device,
                        )
                        row = self._row(unit, cell, index, mapping, facts)
                    if row is None:
                        raise RuntimeError(f"episode {key} produced no result")
                    append_jsonl(path, row)
                    done_keys.add(key)
        finally:
            speaker.task.config = original
        return len(pending)

    def _row(self, unit, cell, index, mapping, facts):
        mismatch = (
            facts["observed_secret"] != cell["secret"]
            or facts["observed_slot0_color"] != cell["slot0_color"]
        )
        row = {
            "key": episode_key(unit, index),
            **{k: unit[k] for k in unit if k != "episodes"},
            "episode": index,
            "secret": cell["secret"],
            "slot0_color": cell["slot0_color"],
            "speaker_run_id": self.specs[unit["speaker"]].wandb_run_id,
            "mover_run_id": self.specs[unit["mover"]].wandb_run_id,
            "mapping": mapping,
            "fixture_mismatch": bool(mismatch),
            **facts,
        }
        return row

    def close(self):
        for experiment in self._experiments.values():
            close_reloaded_experiment(experiment)
        self._experiments.clear()


# --------------------------------------------------------------------- report


def select(rows, **criteria):
    return [row for row in rows if all(row.get(k) == v for k, v in criteria.items())]


def calibration_mappings(rows, names, mode):
    """Chosen mapping per ordered pair from calibration episodes only.

    ``None`` means calibration episodes are still missing. When they exist but
    a speaker never sent a symbol, no alignment is identifiable: identity is
    used and the entry is flagged ``uninformative``.
    """
    calibration = {
        name: select(rows, split="calibration", speaker=name, mover=name, mode=mode)
        for name in names
    }
    tables = {name: speaker_table(calibration[name]) for name in names}
    result = {}
    for speaker in names:
        for mover in names:
            if not calibration[speaker] or not calibration[mover]:
                result[speaker, mover] = (None, {})
            elif not tables[speaker] or not tables[mover]:
                result[speaker, mover] = ("identity", {"uninformative": True})
            else:
                result[speaker, mover] = choose_mapping(tables[speaker], tables[mover])
    return result


def build_summary(
    rows, runs, controls, modes, *, resamples=2000, seed=0, scenario=SCENARIO
):
    names = [run.name for run in runs]
    summary = {
        "schema_version": 1,
        "scenario": scenario,
        "chance_reference": {
            "success": CHANCE,
            "caveat": (
                "Balanced secret x layout cells; timeouts count as failures in "
                "success and are reported separately."
            ),
        },
        "pairing": (
            "Conditions are independent samples on identical balanced cells; "
            "equal seeds do not give paired episodes."
        ),
        "selfplay": {},
        "causal": {},
        "generalization": {},
        "crossplay": {},
        "calibration": {},
    }
    for mode in modes:
        test = select(rows, split="test", mode=mode)
        selfplay = select(test, suite="selfplay")
        by_run = defaultdict(lambda: defaultdict(list))
        for row in selfplay:
            by_run[row["speaker"]][row["condition"]].append(row)
        summary["selfplay"][mode] = {
            run: {c: summarize(r) for c, r in sorted(conditions.items())}
            for run, conditions in sorted(by_run.items())
        }
        cohort = {name: by_run[name] for name in names if name in by_run}
        if cohort:
            summary["causal"][mode] = causal_deltas(
                cohort, resamples=resamples, seed=seed
            )
        natural = {
            name: success_rate(by_run[name].get("natural", [])) for name in names
        }
        general = defaultdict(dict)
        for row in select(test, suite="generalization"):
            general[row["speaker"]].setdefault(row["variant"], []).append(row)
        summary["generalization"][mode] = {
            run: {
                variant: {
                    "family": variant_rows[0]["family"],
                    "summary": summarize(variant_rows),
                    "success": success_rate(variant_rows),
                    "in_distribution_success": natural.get(run),
                    "delta": _delta(natural.get(run), success_rate(variant_rows)),
                    "retained_ratio": _ratio(
                        success_rate(variant_rows), natural.get(run)
                    ),
                }
                for variant, variant_rows in sorted(variants.items())
            }
            for run, variants in sorted(general.items())
        }
        crossplay = select(test, suite="crossplay")
        if crossplay:
            mappings = calibration_mappings(rows, names, mode)
            summary["calibration"][mode] = {
                f"{s}->{m}": {"chosen": chosen, "scores": scores}
                for (s, m), (chosen, scores) in mappings.items()
            }
            summary["crossplay"][mode] = {}
            for alignment in CROSSPLAY_ALIGNMENTS:
                rates = {}
                cells = {}
                for speaker in names:
                    for mover in names:
                        pair_rows = select(
                            crossplay, speaker=speaker, mover=mover, condition=alignment
                        )
                        if pair_rows:
                            rates[speaker, mover] = success_rate(pair_rows)
                            cells[f"{speaker}->{mover}"] = summarize(pair_rows)["task"]
                summary["crossplay"][mode][alignment] = {
                    **crossplay_matrix(rates, names, resamples=resamples, seed=seed),
                    "pairs": cells,
                }
    return summary


def _delta(reference, value):
    return None if reference is None or value is None else reference - value


def _ratio(value, reference):
    return None if value is None or not reference else value / reference


def _fmt(value, digits=3):
    return "-" if value is None else f"{value:.{digits}f}"


def _fmt_rate(entry):
    if not entry or entry["rate"] is None:
        return "-"
    low, high = entry["wilson95"]
    return f"{entry['rate']:.3f} [{low:.3f}, {high:.3f}] (n={entry['denominator']})"


def render_report(summary, config):
    lines = [
        "# Simple Communication evaluation",
        "",
        f"Runs: {', '.join(config['runs'])}. Chance reference: success "
        f"{CHANCE} on balanced secret x layout cells.",
        "",
        "Blocking the channel is an observation-distribution shift; the "
        "silence/swap/random delivery interventions keep channel availability, "
        "traffic and cooldown and are the causal listening tests.",
        "",
    ]
    for mode, runs in summary["selfplay"].items():
        lines += [
            f"## Self-play ({mode})",
            "",
            "| run | condition | success [Wilson 95%] | wrong | timeout | "
            "first-choice acc | I(secret;msg) | I(msg;choice) | "
            "I(slot;msg) | I(msg;slot choice) |",
            "|---|---|---|---|---|---|---|---|---|---|",
        ]
        for run, conditions in runs.items():
            for condition, entry in conditions.items():
                task = entry["task"]
                lines.append(
                    f"| {run} | {condition} | {_fmt_rate(task['success'])} | "
                    f"{_fmt(task['wrong_choice']['rate'])} | "
                    f"{_fmt(task['timeout']['rate'])} | "
                    f"{_fmt_rate(task['first_choice_accuracy'])} | "
                    f"{_fmt(entry['signalling']['mi_secret_message_bits'])} | "
                    f"{_fmt(entry['listening']['mi_message_choice_bits'])} | "
                    f"{_fmt(entry['signalling']['mi_slot_message_bits'])} | "
                    f"{_fmt(entry['listening']['mi_message_choice_slot_bits'])} |"
                )
        lines.append("")
        causal = summary["causal"].get(mode)
        if causal:
            lines += [
                f"### Natural minus intervention ({mode}, run-stratified bootstrap)",
                "",
                "| condition | success delta [95%] | accuracy delta [95%] | runs |",
                "|---|---|---|---|",
            ]
            for condition, entry in causal.items():
                s, a = entry["success"], entry["first_choice_accuracy"]
                lines.append(
                    f"| {condition} | {_fmt(s['delta'])} "
                    f"[{_fmt(s['bootstrap95'][0])}, {_fmt(s['bootstrap95'][1])}] | "
                    f"{_fmt(a['delta'])} "
                    f"[{_fmt(a['bootstrap95'][0])}, {_fmt(a['bootstrap95'][1])}] | "
                    f"{s['runs']} |"
                )
            lines.append("")
    for mode, runs in summary["generalization"].items():
        if not runs:
            continue
        lines += [
            f"## Generalization ({mode})",
            "",
            "| run | variant | family | success | delta vs ID | retained |",
            "|---|---|---|---|---|---|",
        ]
        for run, variants in runs.items():
            for variant, entry in variants.items():
                lines.append(
                    f"| {run} | {variant} | {entry['family']} | "
                    f"{_fmt_rate(entry['summary']['task']['success'])} | "
                    f"{_fmt(entry['delta'])} | {_fmt(entry['retained_ratio'])} |"
                )
        lines.append("")
    for mode, alignments in summary["crossplay"].items():
        for alignment, entry in alignments.items():
            names = list(entry["matrix"])
            lines += [
                f"## Cross-play {alignment} ({mode}): speaker rows x mover columns",
                "",
                "| speaker \\ mover | " + " | ".join(names) + " |",
                "|---|" + "---|" * len(names),
            ]
            for speaker in names:
                lines.append(
                    f"| {speaker} | "
                    + " | ".join(_fmt(entry["matrix"][speaker][m]) for m in names)
                    + " |"
                )
            boot = entry["run_bootstrap95"]
            lines += [
                "",
                f"Diagonal {_fmt(entry['diagonal_mean'])} "
                f"[{_fmt(boot['diagonal'][0])}, {_fmt(boot['diagonal'][1])}], "
                f"off-diagonal {_fmt(entry['off_diagonal_mean'])} "
                f"[{_fmt(boot['off_diagonal'][0])}, {_fmt(boot['off_diagonal'][1])}], "
                f"gap {_fmt(entry['gap'])} "
                f"[{_fmt(boot['gap'][0])}, {_fmt(boot['gap'][1])}].",
                "",
            ]
        if mode in summary["calibration"]:
            lines += [
                f"Calibration mappings ({mode}, calibration split only): "
                + ", ".join(
                    f"{pair}={entry['chosen']}"
                    for pair, entry in summary["calibration"][mode].items()
                ),
                "",
            ]
    return "\n".join(lines) + "\n"


def publish_wandb(summary, config, project, entity=None):
    """Optional presentation; local artifacts stay authoritative."""
    try:
        import wandb

        run = wandb.init(
            project=project,
            entity=entity,
            job_type="evaluation",
            name=f"simple_communication_eval_{Path(config['output_dir']).name}",
            config={
                "source_run_ids": config["source_run_ids"],
                "checkpoints": config["checkpoints"],
                "modes": config["modes"],
            },
        )
        rows = []
        for mode, runs in summary["selfplay"].items():
            for name, conditions in runs.items():
                for condition, entry in conditions.items():
                    rows.append(
                        [mode, name, condition, entry["task"]["success"]["rate"]]
                    )
        run.log(
            {
                "selfplay": wandb.Table(
                    columns=["mode", "run", "condition", "success"], data=rows
                )
            }
        )
        for mode, alignments in summary["crossplay"].items():
            for alignment, entry in alignments.items():
                names = list(entry["matrix"])
                run.log(
                    {
                        f"crossplay/{mode}/{alignment}": wandb.Table(
                            columns=["speaker", *names],
                            data=[
                                [s, *[entry["matrix"][s][m] for m in names]]
                                for s in names
                            ],
                        )
                    }
                )
        run.summary["summary_json"] = json.dumps(summary)
        run.finish()
    except Exception as exc:  # W&B must never lose local results
        warnings.warn(f"W&B publishing failed: {exc}", stacklevel=2)


# ------------------------------------------------------------------------ CLI


def episode_logs(output_dir):
    return sorted(Path(output_dir).glob("episodes*.jsonl"))


def load_rows(output_dir):
    rows, seen = [], set()
    for path in episode_logs(output_dir):
        for row in read_jsonl(path):
            if row["key"] not in seen:
                seen.add(row["key"])
                rows.append(row)
    return rows


def parse_shard(text):
    if text is None:
        return None
    index, count = (int(v) for v in text.split("/"))
    if not 0 <= index < count:
        raise argparse.ArgumentTypeError("--shard must be i/n with 0 <= i < n")
    return index, count


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "sources", nargs="+", help="cohort manifest JSON or experiment directories"
    )
    parser.add_argument(
        "--suite",
        choices=("selfplay", "crossplay", "generalization", "full"),
        default="selfplay",
    )
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--calibration-episodes", type=int, default=100)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument(
        "--conditions",
        nargs="+",
        choices=SELFPLAY_CONDITIONS + CONTROL_CONDITIONS,
        default=list(SELFPLAY_CONDITIONS + CONTROL_CONDITIONS),
    )
    parser.add_argument("--variants", nargs="+", help="generalization variants")
    parser.add_argument("--seed", type=int, default=1042)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--shard", type=parse_shard, help="i/n: run every n-th block")
    parser.add_argument(
        "--summarize-only", action="store_true", help="rebuild reports from logs"
    )
    parser.add_argument("--bootstrap-resamples", type=int, default=2000)
    parser.add_argument("--video-dir", type=Path, help="audit videos (cell s1_l1)")
    parser.add_argument("--trace", action="store_true")
    parser.add_argument("--wandb-project")
    parser.add_argument("--wandb-entity")
    parser.add_argument(
        "--device",
        default="auto",
        help="policy inference device (auto, cuda, cpu)",
    )
    parser.add_argument(
        "--scenario",
        choices=sorted(SUPPORTED_SCENARIOS),
        default=None,
        help="override fixture directory selection for simple_communication vs simple_no_communication",
    )
    parser.add_argument(
        "--fixtures-dir",
        type=Path,
        default=None,
        help="directory containing variants.json and held-out .cfg/.wad fixtures",
    )
    args = parser.parse_args(argv)
    if args.device == "auto":
        args.device = "cuda" if torch.cuda.is_available() else "cpu"
    if args.output_dir.resolve().name == "config.pkl":
        parser.error("--output-dir must be a directory")

    import vizdoom as vzd

    runs, controls, meta = load_cohort(args.sources)
    suites = (
        ("selfplay", "generalization", "crossplay")
        if args.suite == "full"
        else (args.suite,)
    )
    if "crossplay" in suites and len(runs) < 2:
        if args.suite != "full":
            parser.error("cross-play needs at least two independently trained runs")
        print("only one run: skipping cross-play in the full suite", file=sys.stderr)
        suites = tuple(suite for suite in suites if suite != "crossplay")
    detected_scenario = args.scenario or SCENARIO
    if args.scenario is None:
        first_exp = Path(runs[0].experiment)
        if "no_communication" in first_exp.name or "mobile" in first_exp.name:
            detected_scenario = "simple_no_communication"
    fixture_dir = SCENARIO_FIXTURE_DIRS[detected_scenario]
    if args.fixtures_dir is not None:
        variants = load_fixtures(
            args.fixtures_dir.parent, fixture_dir=args.fixtures_dir.name
        )
    else:
        variants = load_fixtures(vzd.scenarios_path, fixture_dir=fixture_dir)
    if args.variants:
        unknown = set(args.variants) - set(variants)
        if unknown:
            parser.error(f"unknown variants: {sorted(unknown)}")
    units = build_work_units(
        suites=suites,
        runs=runs,
        controls=controls,
        variants=variants,
        modes=args.modes,
        conditions=args.conditions,
        episodes=args.episodes,
        calibration_episodes=args.calibration_episodes,
        generalization_variants=args.variants,
    )
    units = shard_units(units, args.shard)
    output_dir = args.output_dir.expanduser().resolve()
    log_name = (
        "episodes.jsonl"
        if args.shard is None
        else f"episodes.shard{args.shard[0]}of{args.shard[1]}.jsonl"
    )
    log_path = output_dir / log_name
    evaluator = Evaluator(
        runs + controls,
        output_dir,
        seed=args.seed,
        video_dir=args.video_dir,
        trace=args.trace,
        device=args.device,
    )
    pending_calibrated = 0
    try:
        if not args.summarize_only:
            done = {row["key"] for row in load_rows(output_dir)}
            threads = torch.get_num_threads()
            torch.set_num_threads(1)
            try:
                with redirect_stdout(sys.stderr):
                    for unit in units:
                        mapping = None
                        if unit["condition"] == "calibrated":
                            mappings = calibration_mappings(
                                load_rows(output_dir),
                                [run.name for run in runs],
                                unit["mode"],
                            )
                            mapping = mappings[unit["speaker"], unit["mover"]][0]
                            if mapping is None:
                                pending_calibrated += 1
                                continue
                        evaluator.run_unit(unit, variants, log_path, done, mapping)
            finally:
                torch.set_num_threads(threads)
        rows = load_rows(output_dir)
        config = {
            "schema_version": 1,
            "scenario": detected_scenario,
            "output_dir": str(output_dir),
            "sources": [str(s) for s in args.sources],
            "cohort": meta,
            "runs": [run.name for run in runs],
            "controls": [run.name for run in controls],
            "source_run_ids": {run.name: run.wandb_run_id for run in runs + controls},
            "checkpoints": evaluator.checkpoints,
            "checkpoint_rule": meta["checkpoint_rule"],
            "suite": args.suite,
            "modes": args.modes,
            "conditions": args.conditions,
            "episodes_per_condition": args.episodes,
            "calibration_episodes": args.calibration_episodes,
            "seed": args.seed,
            "shard": args.shard,
            "variants": {
                name: {"family": v["family"], "overrides": v["overrides"]}
                for name, v in variants.items()
            },
            "pending_calibrated_blocks": pending_calibrated,
        }
        atomic_write_json(output_dir / "config.json", config)
        summary = build_summary(
            rows,
            runs,
            controls,
            args.modes,
            resamples=args.bootstrap_resamples,
            seed=args.seed,
            scenario=detected_scenario,
        )
        summary["episodes_logged"] = len(rows)
        summary["pending_calibrated_blocks"] = pending_calibrated
        atomic_write_json(output_dir / "summary.json", summary)
        atomic_write_text(output_dir / "report.md", render_report(summary, config))
        if args.wandb_project:
            publish_wandb(summary, config, args.wandb_project, args.wandb_entity)
    finally:
        evaluator.close()
    if pending_calibrated:
        print(
            f"{pending_calibrated} calibrated cross-play blocks wait for "
            "calibration episodes from other shards; rerun to complete them.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
