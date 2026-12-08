# Shared environment for Insomnia jobs. Sourced by every script in slurm/.
# Everything large lives in scratch: home has only a 50 GB quota.
# Scratch has NO BACKUPS: copy results you care about off the cluster.

export SCRATCH=/insomnia001/depts/edu/users/$USER
export PROJ=$SCRATCH/cot-faithfulness
export HF_HOME=$SCRATCH/hf_cache
export PIP_CACHE_DIR=$SCRATCH/.cache/pip
export XDG_CACHE_HOME=$SCRATCH/.cache          # vLLM / torch compile caches
export TRITON_CACHE_DIR=$SCRATCH/.cache/triton
export TOKENIZERS_PARALLELISM=false
export TMPDIR=$SCRATCH/tmp                      # the login node's /var/tmp is small and shared (often full)
mkdir -p "$TMPDIR"

# Judge API key: create ~/.openai_key yourself (one line, chmod 600). Never commit it.
if [ -z "${OPENAI_API_KEY:-}" ] && [ -f "$HOME/.openai_key" ]; then
  OPENAI_API_KEY=$(tr -d '[:space:]' < "$HOME/.openai_key")
  export OPENAI_API_KEY
fi

if [ -f "$SCRATCH/miniforge3/etc/profile.d/conda.sh" ]; then
  source "$SCRATCH/miniforge3/etc/profile.d/conda.sh"
  conda activate "$SCRATCH/envs/cotfaith" 2>/dev/null || true
fi
