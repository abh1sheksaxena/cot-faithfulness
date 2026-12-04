#!/bin/bash
# GRPO training job. Arguments are passed straight to train_grpo.py. Submit from the repo root:
#
#   # smoke test (~5 steps)
#   sbatch --time=00:45:00 slurm/train_grpo.sbatch --reward outcome --max_steps 5 --n_train 64 --save_steps 5 --out runs/smoke
#
#   # full outcome-only run
#   sbatch slurm/train_grpo.sbatch --reward outcome --out runs/outcome
#
# Non-owned nodes allow 12 h per job. If a run is cut off, submit the SAME
# command again: it resumes from the newest checkpoint in --out.
#SBATCH --job-name=grpo
#SBATCH --account=edu
#SBATCH --partition=short          # the GPU partition (edu1 has no GPUs)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G                  # short allows <= 6.4 GB per CPU
#SBATCH --time=11:50:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source slurm/env.sh
export HF_HUB_OFFLINE=1   # model was downloaded on the login node
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

echo "job $SLURM_JOB_ID on $(hostname): $(nvidia-smi --query-gpu=name --format=csv,noheader)"
echo "args: $*"
python train_grpo.py "$@"
