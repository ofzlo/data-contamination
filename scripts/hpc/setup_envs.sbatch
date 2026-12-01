#!/bin/bash
#SBATCH --job-name=k1_envs
#SBATCH --account=grp_yyang305
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --time=02:00:00
#SBATCH --array=1-2
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --exclude=sc006
#SBATCH --chdir=/scratch/kchanda3/nlp_contam/data-contamination
#SBATCH --output=/scratch/kchanda3/nlp_contam/data-contamination/outputs/logs/k1_envs_%A_%a.log
set -eo pipefail
[[ -n ${SLURM_JOB_ID:-} && ${SLURM_JOB_NAME:-} == k1_envs ]] || { echo 'Run only as the k1_envs SBATCH job'; exit 1; }
[[ $(hostname -s) != sc006 ]] || { echo 'Refusing work on the agent node'; exit 1; }
REPO=/scratch/kchanda3/nlp_contam/data-contamination
cd "$REPO"
case ${SLURM_ARRAY_TASK_ID:-} in
    1) kind=cpu ;;
    2) kind=gpu; export CONDA_OVERRIDE_CUDA=12.6 ;;
    *) echo 'Expected array task 1 (CPU) or 2 (GPU)'; exit 1 ;;
esac
ENV="$HOME/.conda/envs/nlp-contam-$kind"
EVIDENCE="$REPO/outputs/checks/env_${SLURM_ARRAY_JOB_ID}_${SLURM_ARRAY_TASK_ID}"
mkdir -p "$EVIDENCE"
exec > >(tee -a "$EVIDENCE/setup.log") 2>&1
trap 'rc=$?; echo "environment job exit=$rc at $(date -Is)"; exit "$rc"' EXIT
module purge
module load mamba/latest
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export PIP_NO_INPUT=1
export PIP_DISABLE_PIP_VERSION_CHECK=1
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
# Solve the CUDA environment on a CPU node; no GPU is needed for installation.
if [[ ${ENV_CHECK_ONLY:-0} != 1 ]]; then
    [[ ! -e $ENV ]] || { echo "Refusing to modify existing environment: $ENV"; exit 1; }
    mamba env create -y -p "$ENV" -f "environments/$kind.yml"
fi
source activate "$ENV"
if [[ ${ENV_CHECK_ONLY:-0} != 1 ]]; then
    python -m pip install --no-deps -e .
fi
python -m pip check
python - "$kind" <<'PY'
import os, site, sys
assert not site.ENABLE_USER_SITE, 'User-site packages must be isolated'
assert sys.prefix == os.environ['CONDA_PREFIX'], 'Wrong environment interpreter'
import numpy, scipy, pandas, yaml, PIL, pyarrow, pytest, huggingface_hub
import contam.config
from pycocoevalcap.cider.cider import Cider
assert sys.version_info[:2] == (3, 11)
if sys.argv[1] == 'gpu':
    import torch, torchvision, peft, accelerate, sentencepiece
    from transformers import AutoModelForVision2Seq, AutoProcessor
    assert torch.version.cuda is not None, 'Expected a CUDA-enabled PyTorch build'
    print('PyTorch:', torch.__version__, 'CUDA build:', torch.version.cuda)
    print('GPU runtime not tested in this CPU installation job')
else:
    import spacy
print('Environment import checks passed:', sys.executable)
PY
mamba env export --from-history > "$EVIDENCE/environment-history.yml"
mamba env export > "$EVIDENCE/environment-resolved.yml"
python -m pip freeze > "$EVIDENCE/pip-freeze.txt"
if [[ $kind == cpu ]]; then
    java -version
    python -m pytest -q tests/test_build_g1.py tests/test_manifest_check.py
fi
printf 'READY %s %s\n' "$ENV" "$(date -Is)" > "$EVIDENCE/READY"
