#!/bin/bash
#SBATCH -J k2_stage
#SBATCH -A grp_yyang305
#SBATCH -p htc
#SBATCH --qos=public
#SBATCH -t 00:30:00
#SBATCH -c 4
#SBATCH --mem=16G
#SBATCH --exclude=sc006
#SBATCH --chdir=/scratch/kchanda3/nlp_contam/data-contamination
#SBATCH -o outputs/logs/pull_ocr_supplement_%j.log
set -eo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != sc006 ]] || exit 1
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 HF_HUB_DISABLE_PROGRESS_BARS=1
unset PYTHONPATH PYTHONHOME HF_HUB_OFFLINE TRANSFORMERS_OFFLINE
module purge
module load mamba/latest
source activate "$HOME/.conda/envs/nlp-contam-cpu"
source scripts/hpc/project_hf.env
export CONTAM_DATA_ROOT="$PWD/data" CONTAM_OUTPUTS="$PWD/outputs"
export EVIDENCE="$PWD/outputs/checks/pull_ocr_supplement_${SLURM_JOB_ID}"
mkdir -p "$EVIDENCE"
exec > >(tee -a "$EVIDENCE/download-stage.log") 2>&1
trap 'rc=$?; echo "$rc" > "$EVIDENCE/exit_code"; exit "$rc"' EXIT
REVISION=7a1270de5f904cbb23bef1f33f927df5a5651c04
DEST="$(cd .. && pwd)/data/training/hf_image_archives/ej2/$REVISION"
../.envs/hf-cli/bin/huggingface-cli download ej2/llava-ocr-vqa ocr_vqa.tar \
    --repo-type dataset --revision "$REVISION" --local-dir "$DEST" --max-workers 4
python -m pytest -q tests/test_k2_staging.py tests/test_k2_readiness.py tests/test_hf_download_scripts.py
export K2_COMPONENT=ocr_vqa K2_ARCHIVE="$DEST/ocr_vqa.tar"
python scripts/hpc/stage_k2_images.py
