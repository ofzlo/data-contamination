#!/bin/bash
#SBATCH --job-name=k1_gpu_smoke
#SBATCH --account=grp_yyang305
#SBATCH --partition=htc
#SBATCH --qos=debug
#SBATCH --time=00:05:00
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8G
#SBATCH --exclude=sc006
#SBATCH --chdir=/scratch/kchanda3/nlp_contam/data-contamination
#SBATCH --output=/scratch/kchanda3/nlp_contam/data-contamination/outputs/logs/k1_gpu_smoke_%j.log
set -eo pipefail
[[ -n ${SLURM_JOB_ID:-} && ${SLURM_JOB_NAME:-} == k1_gpu_smoke ]] || { echo 'Run only as the k1_gpu_smoke SBATCH job'; exit 1; }
[[ $(hostname -s) != sc006 ]] || { echo 'Refusing work on the agent node'; exit 1; }
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS
module purge
module load mamba/latest
source activate "$HOME/.conda/envs/nlp-contam-gpu"
EVIDENCE="/scratch/kchanda3/nlp_contam/data-contamination/outputs/checks/gpu_smoke_${SLURM_JOB_ID}"
mkdir -p "$EVIDENCE"
exec > >(tee -a "$EVIDENCE/check.log") 2>&1
trap 'rc=$?; echo "$rc" > "$EVIDENCE/exit_code"; exit "$rc"' EXIT
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
python - <<'PY'
import site
import torch
assert not site.ENABLE_USER_SITE
assert torch.cuda.is_available(), 'CUDA driver/runtime unavailable'
assert torch.cuda.device_count() == 1, 'Expected one allocated GPU'
assert torch.cuda.is_bf16_supported(), 'Project requires bf16'
x = torch.ones((512, 512), device='cuda', dtype=torch.bfloat16)
y = x @ x
assert torch.isfinite(y).all().item()
assert (y == 512).all().item()
torch.cuda.synchronize()
print('CUDA/bf16 smoke passed:', torch.cuda.get_device_name(), torch.__version__, torch.version.cuda)
PY
printf 'GPU runtime PASS %s\n' "$(date -Is)" > "$EVIDENCE/PASS"
