#!/bin/bash
#SBATCH --job-name=qwenvl
#SBATCH --account=befo-delta-gpu
#SBATCH --partition=gpuA40x4
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=64
#SBATCH --mem=240000M
#SBATCH --gres=gpu:nvidia_a40:4
#SBATCH --time=2-00:00:00

# Partition configuration helper
# 
# Method 1: Override SLURM directives via command line:
#   sbatch --partition=gpuA100x8 --cpus-per-task=128 --mem=2000000M --gres=gpu:nvidia_a100:8 run_qwen2_5_vl-3b.sh
#   sbatch --partition=gpuA40x4-preempt run_qwen2_5_vl-3b.sh  # Use preempt partition
#   sbatch --partition=gpuA40x4-interactive run_qwen2_5_vl-3b.sh  # Use interactive partition
#
# Method 2: Set PARTITION_CONFIG environment variable (supports preempt/interactive):
#   PARTITION_CONFIG=gpuA100x8 sbatch --partition=gpuA100x8 ... run_qwen2_5_vl-3b.sh
#   PARTITION_CONFIG=gpuA40x4-preempt sbatch --partition=gpuA40x4-preempt run_qwen2_5_vl-3b.sh
#
# Available partition configs:
#   Regular partitions:
#     gpuA40x4   - 4x A40,  64 CPUs,  240GB RAM (default)
#     gpuA100x4  - 4x A100, 64 CPUs,  240GB RAM
#     gpuA100x8  - 8x A100, 128 CPUs, 2000GB RAM
#     gpuH200x8  - 8x H200, 96 CPUs,  2000GB RAM
#   Preempt partitions (lower priority, can be preempted, may start faster):
#     gpuA40x4-preempt  - 4x A40,  64 CPUs,  240GB RAM
#     gpuA100x4-preempt - 4x A100, 64 CPUs,  240GB RAM
#   Interactive partitions (for interactive/short jobs):
#     gpuA40x4-interactive  - 4x A40,  64 CPUs,  240GB RAM
#     gpuA100x4-interactive - 4x A100, 64 CPUs,  240GB RAM
#     gpuA100x8-interactive - 8x A100, 128 CPUs, 2000GB RAM
#     gpuH200x8-interactive - 8x H200, 96 CPUs,  2000GB RAM

source /u/gzeng/.bashrc
source /u/gzeng/miniconda3/etc/profile.d/conda.sh
conda activate vr1
export WANDB_ENTITY=zgn21

set -x

# Set partition-specific configuration if PARTITION_CONFIG is set
PARTITION_CONFIG=${PARTITION_CONFIG:-gpuA40x4}

# Extract base partition name (remove -preempt or -interactive suffix)
BASE_PARTITION=$(echo $PARTITION_CONFIG | sed 's/-preempt$//; s/-interactive$//')

case $BASE_PARTITION in
    gpuA40x4|gpuA100x4)
        GPUS_PER_NODE=4
        ;;
    gpuA100x8|gpuH200x8)
        GPUS_PER_NODE=8
        ;;
    *)
        echo "Warning: Unknown PARTITION_CONFIG=$PARTITION_CONFIG (base=$BASE_PARTITION), using default (4 GPUs)"
        GPUS_PER_NODE=4
        ;;
esac

MICRO_BATCH_SIZE=16
ADV_ESTIMATOR=${1:-rloo}

python3 -m verl.trainer.main_ppo \
    algorithm.adv_estimator=$ADV_ESTIMATOR \
    data.train_files=$HOME/data/geo3k/train.parquet \
    data.val_files=$HOME/data/geo3k/test.parquet \
    data.train_batch_size=512 \
    data.max_prompt_length=1024 \
    data.max_response_length=2048 \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.image_key=images \
    actor_rollout_ref.model.path=/work/nvme/bdtp/gzeng/vision-r1/Qwen/Qwen2.5-VL-3B-It \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.rollout.agent.num_workers=1 \
    actor_rollout_ref.model.use_fused_kernels=True \
    actor_rollout_ref.actor.ppo_mini_batch_size=128 \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$MICRO_BATCH_SIZE \
    actor_rollout_ref.actor.use_kl_loss=True \
    actor_rollout_ref.actor.kl_loss_coef=0.01 \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0 \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$MICRO_BATCH_SIZE \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    +actor_rollout_ref.rollout.engine_kwargs.vllm.disable_mm_preprocessor_cache=True \
    actor_rollout_ref.rollout.gpu_memory_utilization=0.5 \
    actor_rollout_ref.rollout.enable_chunked_prefill=False \
    actor_rollout_ref.rollout.enforce_eager=True \
    actor_rollout_ref.rollout.free_cache_engine=True \
    actor_rollout_ref.rollout.n=5 \
    actor_rollout_ref.rollout.val_kwargs.temperature=0.7 \
    actor_rollout_ref.rollout.val_kwargs.top_p=0.95 \
    actor_rollout_ref.rollout.val_kwargs.n=16 \
    actor_rollout_ref.rollout.val_kwargs.do_sample=True \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$MICRO_BATCH_SIZE \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.use_kl_in_reward=False \
    trainer.critic_warmup=0 \
    trainer.logger='["console","wandb"]' \
    trainer.project_name=verl_grpo_example_geo3k \
    trainer.experiment_name=3b_${ADV_ESTIMATOR} \
    trainer.n_gpus_per_node=${GPUS_PER_NODE} \
    trainer.nnodes=1 \
    trainer.save_freq=-1 \
    trainer.test_freq=5 \
    trainer.val_before_train=True \
    trainer.total_epochs=50 "${@:2}"
