#!/bin/bash
#SBATCH --job-name=k2_checks
#SBATCH --account=grp_yyang305
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --time=00:30:00
#SBATCH --array=1-3
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --exclude=sc006
#SBATCH --chdir=/scratch/kchanda3/nlp_contam/data-contamination
#SBATCH --output=/scratch/kchanda3/nlp_contam/data-contamination/outputs/logs/k2_checks_%A_%a.log
set -eo pipefail
[[ -n ${SLURM_JOB_ID:-} && ${SLURM_JOB_NAME:-} == k2_checks ]] || { echo 'Run only as the k2_checks SBATCH job'; exit 1; }
[[ $(hostname -s) != sc006 ]] || { echo 'Refusing work on the agent node'; exit 1; }
cd /scratch/kchanda3/nlp_contam/data-contamination
export CONTAM_DATA_ROOT="$PWD/data" CONTAM_OUTPUTS="$PWD/outputs"
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONOPTIMIZE=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export CUDA_VISIBLE_DEVICES=''
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS
unset PYTHONPATH PYTHONHOME
export EVIDENCE="$PWD/outputs/checks/k2_checks_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$EVIDENCE"
exec > >(tee -a "$EVIDENCE/check.log") 2>&1
trap 'rc=$?; echo "$rc" > "$EVIDENCE/exit_code"; echo "checks exit=$rc at $(date -Is)"; exit "$rc"' EXIT
module purge
module load mamba/latest
case $SLURM_ARRAY_TASK_ID in
    1) source activate "$HOME/.conda/envs/nlp-contam-cpu" ;;
    2|3) source activate "$HOME/.conda/envs/nlp-contam-gpu" ;;
    *) exit 2 ;;
esac
source scripts/hpc/project_hf.env
python -m pip check
if [[ $SLURM_ARRAY_TASK_ID != 3 ]]; then
    # Include Java tests when available; model/GPU tests require a separate GPU allocation.
    python -m pytest -q -ra -m 'not gpu' --junitxml="$EVIDENCE/pytest.xml" \
        -o cache_dir="$EVIDENCE/pytest-cache" --basetemp="$EVIDENCE/test-tmp"
else
    status=0
    python -m pytest -q tests/test_k2_readiness.py --junitxml="$EVIDENCE/checker-tests.xml" || status=1
    sha256sum -c /scratch/kchanda3/nlp_contam/26f-CSE576/outputs/runs/data_sha256_A.txt --ignore-missing \
        | tee "$EVIDENCE/reference-hashes.log" || status=1
    python scripts/hpc/check_k2_readiness.py || status=1
    exit "$status"
fi
