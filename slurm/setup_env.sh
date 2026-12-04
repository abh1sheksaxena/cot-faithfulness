#!/bin/bash
# One-time setup. Run on the LOGIN node (it needs internet):
#   bash slurm/setup_env.sh
# Installs Miniforge + a Python env in scratch and downloads the model.
# Safe to rerun: finished steps are skipped.
set -euo pipefail
source "$(dirname "$0")/env.sh"
mkdir -p "$SCRATCH" "$HF_HOME" "$PIP_CACHE_DIR" logs runs results   # Slurm needs logs/ to exist

# Version pins (override with e.g. VLLM_VERSION=0.10.1 bash slurm/setup_env.sh).
# vLLM pins its own torch; TRL must support vllm_mode="colocate" and generation_kwargs.
VLLM_VERSION=${VLLM_VERSION:-0.9.2}
TRL_VERSION=${TRL_VERSION:-0.19.1}
# Pin transformers/peft too: unpinned, pip picks transformers 5.x, which these vllm/trl versions predate.
TRANSFORMERS_VERSION=${TRANSFORMERS_VERSION:-4.53.2}
PEFT_VERSION=${PEFT_VERSION:-0.16.0}
DATASETS_VERSION=${DATASETS_VERSION:-3.6.0}
ACCELERATE_VERSION=${ACCELERATE_VERSION:-1.8.1}

if [ ! -d "$SCRATCH/miniforge3" ]; then
  echo ">> installing Miniforge into $SCRATCH/miniforge3"
  curl -fsSL -o /tmp/miniforge_$USER.sh \
    https://github.com/conda-forge/miniforge/releases/latest/download/Miniforge3-Linux-x86_64.sh
  bash /tmp/miniforge_$USER.sh -b -p "$SCRATCH/miniforge3"
  rm -f /tmp/miniforge_$USER.sh
fi
source "$SCRATCH/miniforge3/etc/profile.d/conda.sh"

if [ ! -d "$SCRATCH/envs/cotfaith" ]; then
  echo ">> creating env $SCRATCH/envs/cotfaith"
  conda create -y -p "$SCRATCH/envs/cotfaith" python=3.11
fi
conda activate "$SCRATCH/envs/cotfaith"

echo ">> installing packages (vllm $VLLM_VERSION, trl $TRL_VERSION)"
PIP_OPTS="--timeout 120 --retries 10 --resume-retries 20"   # large wheels (torch) get cut off on the login node
pip install $PIP_OPTS "vllm==$VLLM_VERSION"
pip install $PIP_OPTS "trl==$TRL_VERSION" "transformers==$TRANSFORMERS_VERSION" "peft==$PEFT_VERSION" "datasets==$DATASETS_VERSION" "accelerate==$ACCELERATE_VERSION" pandas matplotlib tabulate pytest openai

echo ">> downloading Qwen/Qwen2.5-1.5B into $HF_HOME"
python -c "from huggingface_hub import snapshot_download; print(snapshot_download('Qwen/Qwen2.5-1.5B'))"

echo ">> versions"
python -c "import torch, transformers, trl, peft, vllm; print('torch', torch.__version__, '| transformers', transformers.__version__, '| trl', trl.__version__, '| peft', peft.__version__, '| vllm', vllm.__version__)"
echo ">> done. Next: sbatch slurm/check_node.sbatch"
