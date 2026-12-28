# Multi-Agent Paper Reproduction

Self-contained scripts to reproduce the multi-agent PettingZoo experiments, evaluations, and figures in the paper. Paper settings (200 deterministic episodes, final checkpoint, all 5 audio ablations) are the CLI defaults.

## Environment recipes

From the repository root, use `from paper_repro.marl.envs import make, list_scenarios`.
For example, `make(scenario="simple_tag_audio", num_agents=4, frame_stack=4)`
loads the packaged config. Pass `config_file` alongside `scenario` to reuse a
recipe with a different map. Recipes, reward shaping, communication and vector
features live in `paper_repro/marl/envs/` and are separate from the installed
ViZDoom package.

The paper factory requests 22,050 Hz and eight tics (5,040 stereo samples)
for audio. `AudioSpectrogramWrapper` converts each frame independently to
uint8 log-frequency dBFS planes. Observations have `3*K` RGB and `2*K` audio
channels for stack depth K. Global state concatenates agents in roster order.
The scenario wrapper runs next, followed by user wrappers, optional shared
rewards and vector features. The final info filter removes raw notifications
and reset snapshots after the wrappers consume them.

## Legacy checkpoints

The scoped loader in `marl/bot_eval_policy.py` handles trusted BenchMARL
config pickles with either `vizdoom.pettingzoo_wrapper` or `pettingzoo_wrapper`
as the old package. Package-level `make` and scenario-bound partials restore
the paper factory. `VizdoomParallelEnv` resolves to the core class.
Scenario, reward, vector, communication and audio globals resolve under
`paper_repro.marl.envs`, including the older `reward_wrappers`, `info_wrappers`,
`vector_obs`, `communication` and `audio_observations` names.
The evaluation modules `duel_validity_eval`, `hide_and_seek_validity` and
`eval_utils` now resolve directly under `paper_repro`.

The retired `base_pettingzoo_env_pipes` and `base_pettingzoo_env_shm` backends
and their serialized worker layouts are unsupported. The loader remaps Python
symbols and does not migrate live environment instances or deleted helpers.

## Setup

Install build prerequisites, build ViZDoom in editable mode (with OpenAL + libsndfile enabled for `simple_tag_audio`), and install training/evaluation dependencies:

```sh
pip install -U pip setuptools wheel cmake pybind11-stubgen
pip install -e . --no-build-isolation
pip install torch==2.7.1 torchvision==0.22.1 benchmarl==1.5.2 torchrl==0.11.1 \
  tensordict==0.11.0 pettingzoo==1.24.3 wandb==0.22.1 gymnasium==0.29.1 \
  pygame-ce==2.5.7 imageio==2.37.3 imageio-ffmpeg==0.6.0 matplotlib
```

Run all commands from the repository root.

## 1. Training (Seeds 42–46)

`paper_repro/train.sh` encodes Appendix Table `tab:ma_hparams` (set `DRY_RUN=1` to inspect commands). Note: original seed-42 runs predated the scenario/metric renames (`simple_no_communication`, `eval/communication/success`); `train.sh` reproduces the current codebase.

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
python -m paper_repro.duel_validity_eval <experiment_dir>
```

### Simple Tag Audio (Ablations and Held-Out Transfer)

Verify stereo audio rendering and generate the held-out `690x690` and `1380x1380` start manifests with [DoomGen](https://github.com/TTomilin/COMRAD/tree/main/DoomGen2) (`paper_repro/assets/` is gitignored):

```sh
python paper_repro/check_simple_tag_env.py simple_tag_audio
python paper_repro/build_simple_tag_audio_heldout.py --doomgen /path/to/DoomGen
```

Evaluate all 5 hunter seeds (`42`–`46`) at 0.6M steps (`checkpoint_614400.pt`) against the shared frozen seed-42 prey checkpoint (exits non-zero if any episode is invalid/censored or audio is silent):

```sh
PREY_CKPT=<seed42_exp_dir>/checkpoints/checkpoint_614400.pt
for exp in <seed42_exp_dir> <seed43_exp_dir> <seed44_exp_dir> <seed45_exp_dir> <seed46_exp_dir>; do
  name=$(basename "$exp")
  python paper_repro/run_simple_tag_audio_eval.py "$exp" \
    --output "eval_out/tag_${name}_train" \
    --hunter-checkpoint checkpoint_614400.pt --prey-checkpoint "$PREY_CKPT" \
    --workers 5 --device cuda

  for size in 690 1380; do
    python paper_repro/run_simple_tag_audio_eval.py "$exp" \
      --output "eval_out/tag_${name}_heldout_${size}" \
      --hunter-checkpoint checkpoint_614400.pt --prey-checkpoint "$PREY_CKPT" \
      --episodes 50 --workers 5 --seed 20000 \
      --start-manifest "paper_repro/assets/tag_audio_heldout_assets/arena_${size}/manifest.json" --device cuda
  done
done
```

### Health Gathering Oracles

```sh
python paper_repro/evaluate_oracle.py \
  --scenario health_gathering_multi_agent --num-agents 2 --episodes 20 --mode both --no-video
```

### Interactive Human vs. Policy Duel

```sh
python paper_repro/play_against_policy.py --checkpoint <exp_dir>/checkpoints/checkpoint_<step>.pt
```

### Simple Communication and Simple No Communication

Generate the balanced 2x2 held-out fixtures with DoomGen's `simple_communication_eval_assets.py` (frozen speaker for `simple_communication`, free-moving speaker for `simple_no_communication`), then evaluate:

```sh
# 5-seed self-play and generalization (with chat)
python -m paper_repro.simple_communication_eval <chat_seed42..46_exp_dirs...> \
  --suite selfplay --device cuda --fixtures-dir <chat_fixtures_dir> --output-dir <chat_eval_dir>
python -m paper_repro.simple_communication_eval <chat_seed42..46_exp_dirs...> \
  --suite generalization --device cuda --fixtures-dir <chat_fixtures_dir> --output-dir <chat_eval_dir>

# 4-seed calibrated cross-play (seeds 43-46, with chat)
python -m paper_repro.simple_communication_eval <chat_seed43..46_exp_dirs...> \
  --suite crossplay --device cuda --fixtures-dir <chat_fixtures_dir> --output-dir <crossplay_eval_dir>

# 5-seed self-play (no chat, mobile speaker)
python -m paper_repro.simple_communication_eval <nochat_seed42..46_exp_dirs...> \
  --suite selfplay --device cuda --fixtures-dir <nochat_fixtures_dir> --output-dir <nochat_eval_dir>
```

## 3. Aggregation and Paper Figures

Create `<results_dir>/5seed/manifest.json` mapping cohort run IDs and per-seed evaluation outputs (`summary.json` preferred; legacy `.md` reports also supported):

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

Export curves, aggregate mean ± SEM summaries, and plot figures:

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
