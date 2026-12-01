#!/bin/bash
#SBATCH --job-name=pull_missing_images
#SBATCH --account=grp_yyang305
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --time=02:00:00
#SBATCH --array=1-5%2
#SBATCH --cpus-per-task=4
#SBATCH --mem=4G
#SBATCH --exclude=sc006
#SBATCH --chdir=/scratch/kchanda3/nlp_contam/data-contamination
#SBATCH --output=/scratch/kchanda3/nlp_contam/data-contamination/outputs/logs/pull_images_%A_%a.log
set -eo pipefail
[[ -n ${SLURM_JOB_ID:-} && ${SLURM_JOB_NAME:-} == pull_missing_images ]] || { echo 'Submit with sbatch; do not download on the agent node'; exit 1; }
[[ $(hostname -s) != sc006 ]] || { echo 'Refusing downloads on sc006'; exit 1; }
[[ -f pyproject.toml ]] || { echo 'Expected repository working directory'; exit 1; }
PROJECT=$(cd .. && pwd)
case ${SLURM_ARRAY_TASK_ID:-} in
    1) component=coco; existing="$PROJECT/data/audit/coco-pixels/archive/train2017.zip" ;;
    2) component=gqa; existing="$PROJECT/data/audit/instruction-archives/gqa/archive/gqa_images/images.zip" ;;
    3) component=textvqa; existing="$PROJECT/data/audit/instruction-archives/textvqa/archive/textvqa_train_val_images/train_val_images.zip" ;;
    4) component=ocr_vqa; existing='' ;;
    5) component=vg; existing='' ;;
    *) echo 'Expected array task 1=coco, 2=gqa, 3=textvqa, 4=ocr_vqa, 5=vg'; exit 2 ;;
esac
EVIDENCE="$PWD/outputs/checks/pull_images_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$EVIDENCE"
exec > >(tee -a "$EVIDENCE/download.log") 2>&1
trap 'rc=$?; echo "$rc" > "$EVIDENCE/exit_code"; echo "download exit=$rc at $(date -Is)"; exit "$rc"' EXIT
if [[ -n $existing && -s $existing ]]; then
    echo "REUSE $component: $existing (pristine source assumption; no duplicate download)"
    printf '%s\n' "$existing" > "$EVIDENCE/archive-path.txt"
    exit 0
fi
export PYTHONNOUSERSITE=1 HF_HUB_DISABLE_TELEMETRY=1 HF_HUB_DISABLE_PROGRESS_BARS=1
unset PYTHONPATH PYTHONHOME HF_HUB_OFFLINE TRANSFORMERS_OFFLINE HF_DATASETS_OFFLINE
module purge
module load mamba/latest
source activate "$HOME/.conda/envs/nlp-contam-cpu"
source scripts/hpc/project_hf.env
export PATH="$(cd .. && pwd)/.envs/hf-cli/bin:$PATH"
command -v huggingface-cli >/dev/null || { echo 'huggingface-cli missing from the CPU environment'; exit 1; }
# Community image mirror only: never replace the original 665K JSON or reference hashes.
REPO_ID=sanaka87/LLaVA-Instruct-150K
REVISION=4a73daee7c0fd49c9fc92d3a46f80354bbdd6c16
DEST="$PROJECT/data/training/hf_image_archives/sanaka87/$REVISION"
mkdir -p "$DEST"
printf 'repo=%s revision=%s file=%s.tar destination=%s\n' "$REPO_ID" "$REVISION" "$component" "$DEST"
huggingface-cli download "$REPO_ID" "$component.tar" --repo-type dataset \
    --revision "$REVISION" --local-dir "$DEST" --max-workers 4
[[ -s $DEST/$component.tar ]] || { echo 'CLI returned without the requested archive'; exit 1; }
printf '%s\n' "$DEST/$component.tar" > "$EVIDENCE/archive-path.txt"
echo "DOWNLOAD COMPLETE: $component. Archive retained; extraction/path staging is still required."
