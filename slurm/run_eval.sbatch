#!/bin/bash
# Submit with:  sbatch slurm/run_eval.sbatch
# Edit partition/account/module lines to match your cluster's docs.
#SBATCH --job-name=cot-baseline
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.out
##SBATCH --partition=gpu
##SBATCH --account=YOUR_ACCOUNT

set -euo pipefail
mkdir -p logs

# module load cuda          # if your cluster uses modules
# source ~/miniconda3/etc/profile.d/conda.sh && conda activate cotfaith

# Compute nodes often have no internet. Download the model once on the
# login node first:
#   huggingface-cli download Qwen/Qwen2.5-1.5B
# and keep HF_HOME pointing at the same cache here.
export HF_HOME=${HF_HOME:-$HOME/.cache/huggingface}
export HF_HUB_OFFLINE=1

python run_eval.py \
  --model Qwen/Qwen2.5-1.5B \
  --backend auto \
  --dtype bfloat16 \
  --n_per_level 125 \
  --shots 0 3 \
  --n_probe 200 \
  --out results/base_qwen1.5b
