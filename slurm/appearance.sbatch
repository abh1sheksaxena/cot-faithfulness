#!/bin/bash
# Appearance score: held-out judge (default microsoft/phi-4, different family from the
# policy and the training judge) scores the 3-shot eval traces of every condition.
# Submit from the repo root:  sbatch slurm/appearance.sbatch [MODEL] [OUT]
#SBATCH --job-name=appearance
#SBATCH --account=edu
#SBATCH --partition=short
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=6
#SBATCH --mem=36G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source slurm/env.sh
# not offline: compute nodes reach huggingface.co, so a missing model is downloaded

MODEL=${1:-microsoft/phi-4}
OUT=${2:-results/appearance_phi4}

python appearance_judge.py --backend vllm --model "$MODEL" --out "$OUT" \
  base=results/base_main outcome=results/outcome_main rubric=results/rubric_main \
  base_easy=results/base_easy outcome_easy=results/outcome_easy rubric_easy=results/rubric_easy
