# Multi-Agent Paper Reproduction

Self-contained scripts to reproduce the multi-agent PettingZoo experiments, evaluations, and figures in the paper.

## Setup

Install build prerequisites, build ViZDoom in editable mode (with OpenAL + libsndfile enabled for `simple_tag_audio`), and install the training/evaluation dependencies:

```sh
pip install -U pip setuptools wheel cmake pybind11-stubgen
pip install -e . --no-build-isolation
pip install torch==2.7.1 torchvision==0.22.1 benchmarl==1.5.2 torchrl==0.11.1 \
  tensordict==0.11.0 pettingzoo==1.24.3 wandb==0.22.1 gymnasium==0.29.1 \
  pygame-ce==2.5.7 imageio==2.37.3 imageio-ffmpeg==0.6.0 matplotlib
```

Run all commands from the repository root.

## 1. Training (Seeds 42–46)

`paper_repro/train.sh` encodes the paper hyperparameters for each scenario (set `DRY_RUN=1` to inspect commands):

```sh
# Competitive
SEEDS="42 43 44 45 46" paper_repro/train.sh multi_duel
SEEDS="42 43 44 45 46" paper_repro/train.sh multi_duel_hide_and_seek
SEEDS="42 43 44 45 46" paper_repro/train.sh simple_tag
SEEDS="42 43 44 45 46" paper_repro/train.sh simple_tag_audio

# Cooperative: Health Gathering (all 8 configs: IPPO/MAPPO x individual/shared x pixels/vector)
for algo in ippo mappo; do
  for mode in individual shared; do
    SEEDS="42 43 44 45 46" ALGO=$algo REWARD_MODE=$mode paper_repro/train.sh health_gathering_multi_agent
    SEEDS="42 43 44 45 46" ALGO=$algo REWARD_MODE=$mode paper_repro/train.sh health_gathering_multi_agent --vector_obs
  done
done

# Cooperative: Communication
SEEDS="42 43 44 45 46" paper_repro/train.sh simple_communication
SEEDS="42 43 44 45 46" paper_repro/train.sh simple_no_communication
```

## 2. Evaluation

### Duel and Hide and Seek

Run on each of the 5 seed experiment directories (`42`–`46`):

```sh
python -m paper_repro.duel_validity_eval <experiment_dir> \
  --episodes 200 --every 0 --last 1 --modes deterministic
```

### Simple Tag Audio (Ablations and Held-Out Transfer)

Verify stereo audio rendering first:

```sh
python paper_repro/check_simple_tag_env.py simple_tag_audio
```

Generate the held-out `690x690` and `1380x1380` start manifests with [DoomGen](https://github.com/TTomilin/COMRAD/tree/main/DoomGen2) (kept outside this repo to keep the tree lean; `paper_repro/assets/` is gitignored):

```sh
python paper_repro/build_simple_tag_audio_heldout.py --doomgen /path/to/DoomGen
```

Evaluate all 5 hunter seeds (`42`–`46`) at 0.6M steps (`checkpoint_614400.pt`) against the shared frozen seed-42 prey checkpoint on the training arena (200 episodes) and both held-out arenas (50 episodes each):

```sh
PREY_CKPT=<seed42_exp_dir>/checkpoints/checkpoint_614400.pt
for exp in <seed42_exp_dir> <seed43_exp_dir> <seed44_exp_dir> <seed45_exp_dir> <seed46_exp_dir>; do
  name=$(basename "$exp")
  python paper_repro/run_simple_tag_audio_eval.py "$exp" \
    --output "eval_out/tag_${name}_train" \
    --hunter-checkpoint checkpoint_614400.pt --prey-checkpoint "$PREY_CKPT" \
    --episodes 200 --workers 5 --modes deterministic \
    --ablations intact muted shuffled blind blind_muted --seed 10000 --device cuda
  python paper_repro/summarize_simple_tag_audio_eval.py "eval_out/tag_${name}_train" --require-audio

  for size in 690 1380; do
    python paper_repro/run_simple_tag_audio_eval.py "$exp" \
      --output "eval_out/tag_${name}_heldout_${size}" \
      --hunter-checkpoint checkpoint_614400.pt --prey-checkpoint "$PREY_CKPT" \
      --episodes 50 --workers 5 --modes deterministic \
      --ablations intact muted shuffled blind blind_muted --seed 20000 \
      --start-manifest "paper_repro/assets/tag_audio_heldout_assets/arena_${size}/manifest.json" --device cuda
    python paper_repro/summarize_simple_tag_audio_eval.py "eval_out/tag_${name}_heldout_${size}" --require-audio
  done
done
```

### Health Gathering Oracles

```sh
python examples/python/evaluate_oracle.py \
  --scenario health_gathering_multi_agent --num-agents 2 --episodes 20 --mode both --no-video
```

### Simple Communication and Simple No Communication

Generate the balanced 2x2 held-out fixtures with DoomGen's `simple_communication_eval_assets.py` (with free-moving speaker for `simple_no_communication`), then evaluate self-play/generalization across all 5 seeds and cross-play across seeds 43–46:

```sh
# 5-seed self-play and generalization
python -m paper_repro.simple_communication_eval <seed42..46_exp_dirs...> \
  --suite selfplay --episodes 200 --modes deterministic --seed 1042 \
  --device cuda --fixtures-dir <fixtures_dir> --output-dir <eval_out_dir>
python -m paper_repro.simple_communication_eval <seed42..46_exp_dirs...> \
  --suite generalization --episodes 200 --modes deterministic --seed 1042 \
  --device cuda --fixtures-dir <fixtures_dir> --output-dir <eval_out_dir>

# 4-seed calibrated cross-play (seeds 43-46)
python -m paper_repro.simple_communication_eval <seed43..46_exp_dirs...> \
  --suite crossplay --episodes 200 --calibration-episodes 100 --modes deterministic \
  --seed 1042 --device cuda --fixtures-dir <fixtures_dir> --output-dir <crossplay_out_dir>
```

## 3. Aggregation and Paper Figures

Create `<results_dir>/5seed/manifest.json` mapping cohort run IDs and per-seed evaluation outputs:

```json
{
  "runs": {
    "duel": ["<5 run IDs>"],
    "hns": ["<5 run IDs>"],
    "tag_64": ["<5 run IDs>"],
    "audio_separate": ["<5 run IDs>"],
    "chat": ["<5 run IDs>"],
    "nochat": ["<5 run IDs>"]
  },
  "duel_reports": ["<5 validity_eval/summary.json paths>"],
  "hns_reports": ["<5 validity_eval/summary.json paths>"],
  "tag_audio_ablation_dirs": ["<5 training-arena eval dirs>"],
  "tag_audio_heldout_690_dirs": ["<5 arena_690 eval dirs>"],
  "tag_audio_heldout_1380_dirs": ["<5 arena_1380 eval dirs>"],
  "comm_chat_summaries": ["<summary.json path(s)>"],
  "comm_nochat_summaries": ["<summary.json path(s)>"]
}
```

Then export curves, aggregate mean ± SEM summaries, and plot all figures:

```sh
python paper_repro/export_wandb_offline_metrics.py <all_exp_dirs...> --out <results_dir>/training_metrics.csv
python paper_repro/aggregate_multiagent_5seed.py <results_dir>
python paper_repro/plot_multiagent_results.py <results_dir> <figures_dir>
```

Capture and plot the scenario layout figures (all 3 pairs):

```sh
python paper_repro/capture_multiagent_scenario.py multi_duel --agents 2 --out <snap_dir>/multi_duel.pkl
python paper_repro/capture_multiagent_scenario.py multi_duel_hide_and_seek --agents 2 --out <snap_dir>/multi_duel_hide_and_seek.pkl
python paper_repro/capture_multiagent_scenario.py simple_tag --agents 4 --out <snap_dir>/simple_tag.pkl
python paper_repro/capture_multiagent_scenario.py simple_tag_audio --agents 4 --out <snap_dir>/simple_tag_audio.pkl
python paper_repro/capture_multiagent_scenario.py simple_communication --agents 2 --say S01 --still 0 --out <snap_dir>/simple_communication.pkl
python paper_repro/capture_multiagent_scenario.py simple_no_communication --agents 2 --out <snap_dir>/simple_no_communication.pkl
python paper_repro/plot_multiagent_scenarios.py <snap_dir> <figures_dir>
```

## Optional: Rebuilding `multi_duel_hide_and_seek.wad`

```sh
python paper_repro/wad/build_multi_duel_hide_and_seek_wad.py --acc /path/to/acc
make -j
```
