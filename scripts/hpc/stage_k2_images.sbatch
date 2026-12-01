#!/bin/bash
#SBATCH -J k2_stage
#SBATCH -A grp_yyang305
#SBATCH -p htc
#SBATCH --qos=public
#SBATCH -t 01:00:00
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --exclude=sc006
#SBATCH --chdir=/scratch/kchanda3/nlp_contam/data-contamination
#SBATCH -o outputs/logs/k2_stage_%j.log
set -eo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != sc006 ]] || exit 1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
unset PYTHONPATH PYTHONHOME
module purge
module load mamba/latest
source activate "$HOME/.conda/envs/nlp-contam-cpu"
export CONTAM_DATA_ROOT="$PWD/data" CONTAM_OUTPUTS="$PWD/outputs"
export EVIDENCE="$PWD/outputs/checks/k2_stage_${SLURM_JOB_ID}"
mkdir -p "$EVIDENCE"
exec > >(tee -a "$EVIDENCE/stage.log") 2>&1
trap 'rc=$?; echo "$rc" > "$EVIDENCE/exit_code"; exit "$rc"' EXIT
python -m pytest -q tests/test_k2_staging.py tests/test_k2_readiness.py tests/test_hf_download_scripts.py
python scripts/hpc/stage_k2_images.py
