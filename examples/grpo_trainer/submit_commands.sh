#!/bin/bash
# =============================================================================
# SLURM Submit Commands for run_qwen2_5_vl-3b.sh
# =============================================================================
# Usage: Copy and paste the desired command to submit your job
# Default algorithm is 'jspo', change the last argument as needed (rloo, grpo, etc.)
# =============================================================================

# -----------------------------------------------------------------------------
# A40x4 Partitions (4 GPUs, 240GB RAM)
# -----------------------------------------------------------------------------

# A40x4 Regular (2-day time limit)
PARTITION_CONFIG=gpuA40x4 sbatch \
    --partition=gpuA40x4 \
    --cpus-per-task=64 \
    --mem=240000M \
    --gres=gpu:nvidia_a40:4 \
    --time=2-00:00:00 \
    examples/grpo_trainer/run_qwen2_5_vl-3b.sh jspo

# A40x4 Interactive (1-hour time limit)
PARTITION_CONFIG=gpuA40x4-interactive sbatch \
    --partition=gpuA40x4-interactive \
    --cpus-per-task=64 \
    --mem=240000M \
    --gres=gpu:nvidia_a40:4 \
    --time=01:00:00 \
    examples/grpo_trainer/run_qwen2_5_vl-3b.sh jspo

# A40x4 Preempt (can be preempted, may start faster)
PARTITION_CONFIG=gpuA40x4-preempt sbatch \
    --partition=gpuA40x4-preempt \
    --cpus-per-task=64 \
    --mem=240000M \
    --gres=gpu:nvidia_a40:4 \
    --time=2-00:00:00 \
    examples/grpo_trainer/run_qwen2_5_vl-3b.sh jspo

# -----------------------------------------------------------------------------
# A100x4 Partitions (4 GPUs, 240GB RAM)
# -----------------------------------------------------------------------------

# A100x4 Regular
PARTITION_CONFIG=gpuA100x4 sbatch \
    --partition=gpuA100x4 \
    --cpus-per-task=64 \
    --mem=240000M \
    --gres=gpu:nvidia_a100:4 \
    --time=2-00:00:00 \
    examples/grpo_trainer/run_qwen2_5_vl-3b.sh jspo

# A100x4 Interactive
PARTITION_CONFIG=gpuA100x4-interactive sbatch \
    --partition=gpuA100x4-interactive \
    --cpus-per-task=64 \
    --mem=240000M \
    --gres=gpu:nvidia_a100:4 \
    --time=01:00:00 \
    examples/grpo_trainer/run_qwen2_5_vl-3b.sh jspo

# A100x4 Preempt
PARTITION_CONFIG=gpuA100x4-preempt sbatch \
    --partition=gpuA100x4-preempt \
    --cpus-per-task=64 \
    --mem=240000M \
    --gres=gpu:nvidia_a100:4 \
    --time=2-00:00:00 \
    examples/grpo_trainer/run_qwen2_5_vl-3b.sh jspo

# -----------------------------------------------------------------------------
# A100x8 Partitions (8 GPUs, 2TB RAM)
# -----------------------------------------------------------------------------

# A100x8 Regular
PARTITION_CONFIG=gpuA100x8 sbatch \
    --partition=gpuA100x8 \
    --cpus-per-task=128 \
    --mem=2000000M \
    --gres=gpu:nvidia_a100:8 \
    --time=2-00:00:00 \
    examples/grpo_trainer/run_qwen2_5_vl-3b.sh jspo

# A100x8 Interactive
PARTITION_CONFIG=gpuA100x8-interactive sbatch \
    --partition=gpuA100x8-interactive \
    --cpus-per-task=128 \
    --mem=1700000M \
    --gres=gpu:nvidia_a100:8 \
    --time=01:00:00 \
    examples/grpo_trainer/run_qwen2_5_vl-3b.sh jspo

# -----------------------------------------------------------------------------
# H200x8 Partitions (8 GPUs, 2TB RAM) - if available
# -----------------------------------------------------------------------------

# H200x8 Regular
PARTITION_CONFIG=gpuH200x8 sbatch \
    --partition=gpuH200x8 \
    --cpus-per-task=96 \
    --mem=2000000M \
    --gres=gpu:h200:8 \
    --time=2-00:00:00 \
    examples/grpo_trainer/run_qwen2_5_vl-3b.sh jspo

# H200x8 Interactive
PARTITION_CONFIG=gpuH200x8-interactive sbatch \
    --partition=gpuH200x8-interactive \
    --cpus-per-task=96 \
    --mem=500000M \
    --gres=gpu:h200:8 \
    --time=01:00:00 \
    examples/grpo_trainer/run_qwen2_5_vl-3b.sh jspo

