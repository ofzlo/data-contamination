#!/bin/bash
#SBATCH --job-name=pull_base_model
#SBATCH --account=grp_yyang305
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --time=02:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --exclude=sc006
#SBATCH --chdir=/scratch/kchanda3/nlp_contam/data-contamination
#SBATCH --output=/scratch/kchanda3/nlp_contam/data-contamination/outputs/logs/pull_model_%j.log
set -eo pipefail
[[ -n ${SLURM_JOB_ID:-} && ${SLURM_JOB_NAME:-} == pull_base_model ]] || { echo 'Submit with sbatch; do not download on the agent node'; exit 1; }
[[ $(hostname -s) != sc006 ]] || { echo 'Refusing downloads on sc006'; exit 1; }
[[ -f pyproject.toml ]] || { echo 'Expected repository working directory'; exit 1; }
EVIDENCE="$PWD/outputs/checks/pull_model_${SLURM_JOB_ID}"
mkdir -p "$EVIDENCE"
exec > >(tee -a "$EVIDENCE/download.log") 2>&1
trap 'rc=$?; echo "$rc" > "$EVIDENCE/exit_code"; echo "download exit=$rc at $(date -Is)"; exit "$rc"' EXIT
export PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
unset PYTHONPATH PYTHONHOME HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
module purge
module load mamba/latest
source activate "$HOME/.conda/envs/nlp-contam-cpu"
source scripts/hpc/project_hf.env
export PATH="$(cd .. && pwd)/.envs/hf-cli/bin:$PATH"
command -v huggingface-cli >/dev/null || { echo 'huggingface-cli missing from the CPU environment'; exit 1; }
echo "Model cache: $HF_HUB_CACHE; no downloads to home"
# Use main so the cache's refs/main also works with existing offline from_pretrained(model_id) calls.
# The returned snapshot path records the exact resolved commit; do not create a separate local-dir copy.
huggingface-cli download llava-hf/llava-1.5-7b-hf --revision main --cache-dir "$HF_HUB_CACHE" \
    --include '*.json' '*.jinja' '*.model' '*.safetensors' --max-workers 4 \
    | tee "$EVIDENCE/model-snapshot.log"
echo 'DOWNLOAD COMPLETE. Model load/forward/backward checks remain necessary; no training submitted.'
