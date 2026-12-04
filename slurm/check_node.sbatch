#!/bin/bash
# Which GPU do we get, can a compute node reach the OpenAI API, and does the env work?
#   sbatch slurm/check_node.sbatch   ->  logs/check-node-<jobid>.out
#SBATCH --job-name=check-node
#SBATCH --account=edu
#SBATCH --partition=short          # the GPU partition (edu1 has no GPUs)
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x-%j.out

source "$(dirname "$0")/env.sh" 2>/dev/null || source slurm/env.sh

echo "== node: $(hostname)"
echo "== GPU"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv

echo "== internet"
for url in https://api.openai.com https://huggingface.co; do
  code=$(curl -sI -m 15 -o /dev/null -w '%{http_code}' "$url"); rc=$?
  echo "$url -> curl exit $rc, HTTP $code   (exit 0 + any HTTP code = reachable)"
done
echo "-- full headers from api.openai.com:"
curl -sI -m 15 https://api.openai.com || echo "(no response)"

echo "== python env"
python -c "import torch; print('torch', torch.__version__, '| cuda available:', torch.cuda.is_available(), '|', torch.cuda.get_device_name(0) if torch.cuda.is_available() else '')" \
  || echo "env not set up yet (run slurm/setup_env.sh on the login node)"
python -c "import vllm, trl; print('vllm', vllm.__version__, '| trl', trl.__version__)" 2>/dev/null || true
