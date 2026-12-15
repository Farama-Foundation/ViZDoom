#!/usr/bin/env bash
# Portable launcher reproducing the paper's multi-agent training configurations
# (Appendix Table "Training setup of all multi-agent scenarios", seeds 42-46).
#
# Usage:
#   paper_repro/train.sh <scenario> [extra pettingzoo_learning.py args...]
#
# Environment overrides:
#   SEEDS="42 43 44 45 46"   Space/colon/comma-separated seeds (default: 42)
#   SAVE_FOLDER=checkpoints  Output checkpoint directory
#   TRAIN_DEVICE=cuda        Training device (default: cuda)
#   WANDB_MODE=offline       W&B logging mode (default: offline)
#   BASE_PORT=20000          Starting UDP port
#   DRY_RUN=1                Print commands without executing
set -euo pipefail

if [ $# -lt 1 ]; then
    echo "Usage: $0 <multi_duel|multi_duel_hide_and_seek|simple_tag|simple_tag_audio|health_gathering_multi_agent|simple_communication|simple_no_communication> [extra args...]" >&2
    exit 2
fi

SCENARIO="$1"
shift
EXTRA_ARGS=("$@")

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
PYTHON="${PYTHON:-python}"
SEEDS_RAW="${SEEDS:-42}"
SAVE_FOLDER="${SAVE_FOLDER:-$REPO_ROOT/checkpoints}"
TRAIN_DEVICE="${TRAIN_DEVICE:-cuda}"
BASE_PORT="${BASE_PORT:-20000}"
DRY_RUN="${DRY_RUN:-0}"

export WANDB_MODE="${WANDB_MODE:-offline}"
export OMP_NUM_THREADS="${OMP_NUM_THREADS:-1}"
export MKL_NUM_THREADS="${MKL_NUM_THREADS:-1}"
export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"

build_cmd() {
    local seed="$1"
    local port="$2"
    cmd=(
        "$PYTHON" -m examples.python.pettingzoo_learning
        --scenario "$SCENARIO"
        --seed "$seed"
        --base_port "$port"
        --resolution 160X120
        --skip_frames 4
        --train_device "$TRAIN_DEVICE"
        --sampling_device cpu
        --buffer_device cpu
        --rollout_steps 2048
        --batch_size 2048
        --lr 5e-5
        --num_epochs 8
        --entropy_coef 0.01
        --no-enable_video
        --save_folder "$SAVE_FOLDER"
    )
    case "$SCENARIO" in
        multi_duel)
            cmd+=(
                --algo ippo --num_agents 2 --num_envs 64 --total_steps 2500000
                --frame_stack 4 --num_minibatches 4 --gamma 0.99
                --evaluation_episodes 20 --evaluation_interval_iters 25
                --bot_eval --bot_eval_interval_episodes 250
                --bot_eval_screening_episodes 10 --bot_eval_final_episodes 50
            )
            ;;
        multi_duel_hide_and_seek)
            cmd+=(
                --algo ippo --num_agents 2 --num_envs 64 --total_steps 5000000
                --frame_stack 4 --num_minibatches 4 --gamma 0.99
                --no-share_policy_params --no-share_critic_params
                --evaluation_episodes 20 --evaluation_interval_iters 25
            )
            ;;
        simple_tag)
            cmd+=(
                --algo ippo --num_agents 4 --num_envs 64 --total_steps 1000000
                --frame_stack 4 --num_minibatches 16 --gamma 0.999
                --no-share_policy_params --no-share_critic_params
                --evaluation_episodes 5 --evaluation_interval_iters 50
            )
            ;;
        simple_tag_audio)
            cmd+=(
                --algo ippo --num_agents 4 --num_envs 32 --total_steps 1000000
                --frame_stack 4 --num_minibatches 16 --gamma 0.999
                --no-share_policy_params --no-share_critic_params
                --checkpoint_every 100 --keep_checkpoints_num 0
                --evaluation_episodes 20 --evaluation_interval_iters 50
            )
            ;;
        health_gathering_multi_agent)
            cmd+=(
                --algo "${ALGO:-ippo}" --num_agents 4 --num_envs 128 --total_steps 1000000
                --frame_stack 1 --num_minibatches 4 --gamma 0.99
                --continuous_actions
                --reward_mode "${REWARD_MODE:-individual}"
                --evaluation_episodes 20 --evaluation_interval_iters 25
            )
            ;;
        simple_communication|simple_no_communication)
            cmd+=(
                --algo mappo --num_agents 2 --num_envs 64 --total_steps 1000000
                --frame_stack 4 --num_minibatches 16 --gamma 0.999
                --share_policy_params --share_critic_params
                --alphabet-size 2 --message-entropy-coef 0.05
                --stage-reward 1 --clue-reward 0 --success-reward 1
                --wrong-press-penalty 10 --timeout-penalty 20
                --evaluation_episodes 5 --evaluation_interval_iters 50
            )
            ;;
        *)
            echo "Unknown paper scenario: $SCENARIO" >&2
            exit 2
            ;;
    esac
    if [ "${#EXTRA_ARGS[@]}" -gt 0 ]; then
        cmd+=("${EXTRA_ARGS[@]}")
    fi
}

cd "$REPO_ROOT"
IFS=':, ' read -r -a SEED_LIST <<< "$SEEDS_RAW"

if [ "$DRY_RUN" != 1 ] && { [ "$SCENARIO" = simple_tag ] || [ "$SCENARIO" = simple_tag_audio ]; }; then
    "$PYTHON" paper_repro/check_simple_tag_env.py "$SCENARIO"
fi

for i in "${!SEED_LIST[@]}"; do
    seed="${SEED_LIST[$i]}"
    port=$(( BASE_PORT + i * 2000 ))
    build_cmd "$seed" "$port"
    printf '%q ' "${cmd[@]}"
    printf '\n'
    if [ "$DRY_RUN" != 1 ]; then
        "${cmd[@]}"
    fi
done
