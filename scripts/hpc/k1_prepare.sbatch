#!/bin/bash
#SBATCH --job-name=k1_prepare
#SBATCH --account=grp_yyang305
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --time=00:10:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=2G
#SBATCH --exclude=sc006
#SBATCH --chdir=/scratch/kchanda3/nlp_contam/data-contamination
#SBATCH --output=/scratch/kchanda3/nlp_contam/data-contamination/outputs/logs/k1_prepare_%j.log
set -eo pipefail
[[ -n ${SLURM_JOB_ID:-} && ${SLURM_JOB_NAME:-} == k1_prepare ]] || { echo 'Run only as the k1_prepare SBATCH job'; exit 1; }
[[ $(hostname -s) != sc006 ]] || { echo 'Refusing work on the agent node'; exit 1; }
REPO=/scratch/kchanda3/nlp_contam/data-contamination
cd "$REPO"
export CONTAM_DATA_ROOT="$REPO/data" CONTAM_OUTPUTS="$REPO/outputs"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS
unset PYTHONPATH PYTHONHOME
EVIDENCE="$REPO/outputs/checks/k1_prepare_${SLURM_JOB_ID}"
mkdir -p "$EVIDENCE"
exec > >(tee -a "$EVIDENCE/check.log") 2>&1
trap 'rc=$?; echo "$rc" > "$EVIDENCE/exit_code"; echo "preparation exit=$rc at $(date -Is)"; exit "$rc"' EXIT
module purge
module load mamba/latest
source activate "$HOME/.conda/envs/nlp-contam-cpu"
python -m pytest -q tests/test_prepare_k1_inputs.py tests/test_build_g1.py tests/test_manifest_check.py
python scripts/hpc/prepare_k1_inputs.py
printf 'Preparation PASS %s\n' "$(date -Is)" > "$EVIDENCE/PASS"
