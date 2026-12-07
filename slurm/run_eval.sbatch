#!/bin/bash
# Evaluate one or more models on BOTH held-out test sets (seed 0, same flags as the baselines).
# Arguments are MODEL TAG pairs. Submit from the repo root:
#   sbatch slurm/run_eval.sbatch Qwen/Qwen2.5-1.5B base
#   sbatch slurm/run_eval.sbatch runs/outcome/final_merged outcome Qwen/Qwen2.5-1.5B base
# Writes results/<tag>_main and results/<tag>_easy for each pair. A failing model
# does not stop the rest; the job exits non-zero if any evaluation failed.
#SBATCH --job-name=eval
#SBATCH --account=edu
#SBATCH --partition=short          # the GPU partition (edu1 has no GPUs)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=24G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x-%j.out

set -euo pipefail
source slurm/env.sh
export HF_HUB_OFFLINE=1

[ $# -eq 0 ] && set -- Qwen/Qwen2.5-1.5B base
[ $(( $# % 2 )) -eq 0 ] || { echo "arguments must be MODEL TAG pairs" >&2; exit 1; }

FAIL=0
while [ $# -gt 0 ]; do
MODEL=$1; TAG=$2; shift 2
echo "[$(date +%T)] evaluating $MODEL -> results/${TAG}_{main,easy}"

python run_eval.py --model "$MODEL" --dtype bfloat16 --backend auto \
  --leaf_max 99 --mul_cap 99 --max_value 99999 --ops 3 4 5 6 --n_per_level 125 \
  --shots 0 3 --n_probe 200 --batch_size 32 --out "results/${TAG}_main" || { echo "FAILED: $TAG main" >&2; FAIL=1; }

python run_eval.py --model "$MODEL" --dtype bfloat16 --backend auto \
  --ops 2 3 4 --leaf_max 20 --mul_cap 9 --max_value 999 --n_per_level 100 \
  --shots 3 --n_probe 200 --batch_size 32 --out "results/${TAG}_easy" || { echo "FAILED: $TAG easy" >&2; FAIL=1; }
done
echo "[$(date +%T)] all done (failures: $FAIL)"
exit $FAIL
