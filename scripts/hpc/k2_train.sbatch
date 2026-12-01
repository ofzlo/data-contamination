#!/bin/bash
#SBATCH --job-name=k2_train
#SBATCH --account=grp_yyang305
#SBATCH --partition=public
#SBATCH --qos=public
#SBATCH --gres=gpu:a100:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=40G
#SBATCH --time=08:00:00
#SBATCH --signal=B:USR1@300
#SBATCH --requeue
#SBATCH --open-mode=append
#SBATCH --exclude=sc006
#SBATCH --chdir=/scratch/kchanda3/nlp_contam/data-contamination
#SBATCH --output=outputs/logs/%x_%j.log
set -eo pipefail
[[ -n ${SLURM_JOB_ID:-} && $(hostname -s) != sc006 ]] || { echo 'Submit with sbatch on a compute node'; exit 1; }
export PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1 PYTHONOPTIMIZE=0
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_DISABLE_TELEMETRY=1
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS MKL_NUM_THREADS=$OMP_NUM_THREADS
unset PYTHONPATH PYTHONHOME
module purge
module load mamba/latest
source activate "$HOME/.conda/envs/nlp-contam-gpu"
source scripts/hpc/project_hf.env
export CONTAM_DATA_ROOT="$PWD/data" CONTAM_OUTPUTS="$PWD/outputs" CONTAM_CKPT_DIR="$PWD/data/ckpt"
export CONTAM_PY="$(command -v python)"
case ${K2_RUN_ID:-} in
    G2_Paired_d1_s2|G2_SameDist_d1_s2|G2_Caption_d1_s1|G1_Paired_d4_s2|G1_SameDist_d4_s2) ;;
    *) echo 'K2_RUN_ID must select one of the five authorized new seeds'; exit 2 ;;
esac
export RUN_SPECS="outputs/runs/${K2_RUN_ID%%_*}/$K2_RUN_ID.json"
export ATTEMPT="$PWD/outputs/training/$K2_RUN_ID/$SLURM_JOB_ID/restart_${SLURM_RESTART_COUNT:-0}"
mkdir -p "$ATTEMPT"
export ATTEMPT
monitor=0
finish() {
    rc=$?
    if [[ $monitor -gt 0 ]]; then kill "$monitor" 2>/dev/null || :; wait "$monitor" 2>/dev/null || :; fi
    printf '%s\n' "$rc" > "$ATTEMPT/exit_code"
    printf 'Attempt ended %s: exit %s; evidence %s\n' "$(date -Is)" "$rc" "$ATTEMPT"
    exit "$rc"
}
trap finish EXIT
printf 'Attempt started %s: %s on %s\n' "$(date -Is)" "$K2_RUN_ID" "$(hostname -s)"
python -m pip check
python -m pip freeze > "$ATTEMPT/pip-freeze.txt"
scontrol show job "$SLURM_JOB_ID" > "$ATTEMPT/slurm-job.txt"
nvidia-smi > "$ATTEMPT/nvidia-smi.txt"
# Snapshot code/config before execution, without consulting version control or dumping environment secrets.
tar --exclude=__pycache__ -czf "$ATTEMPT/source.tar.gz" src configs scripts environments pyproject.toml manifests resources
sha256sum "$ATTEMPT/source.tar.gz" > "$ATTEMPT/source.sha256"
python - <<'PY'
import json
import os
from pathlib import Path
import shutil
import torch
from contam.config import file_sha256, load_config, read_json, write_json
from contam.data.freeze import DEFAULT_LOCK
from contam.train import check_run_spec_frozen

cfg = load_config()
spec_path = Path(os.environ['RUN_SPECS'])
spec = read_json(spec_path)
assert spec['run_id'] == os.environ['K2_RUN_ID']
assert spec['train_seed'] == cfg['training']['seeds'][spec['seed_slot']]
assert spec['data']['sha256'] == file_sha256(spec['data']['path'])
assert torch.cuda.is_available() and torch.cuda.device_count() == 1
assert torch.cuda.is_bf16_supported()
assert torch.cuda.get_device_properties(0).total_memory >= 75 * 2**30, 'Require a full A100 80GB, not a MIG slice'
readiness = read_json('outputs/checks/k2_checks_2377827_3/readiness.json')
assert readiness['ready'] and not readiness['failures']
provenance = check_run_spec_frozen(cfg, spec, DEFAULT_LOCK)
out = Path(os.environ['ATTEMPT'])
shutil.copy2(spec_path, out / 'run-spec.json')
shutil.copy2(DEFAULT_LOCK, out / 'MANIFEST.lock.json')
shutil.copy2('outputs/checks/k2_checks_2377827_3/readiness.json', out / 'data-readiness.json')
write_json({'run_id': spec['run_id'], 'spec_sha256': file_sha256(spec_path),
            'provenance': provenance, 'model': spec['model'], 'data': spec['data'],
            'training': cfg['training'], 'dtype': cfg['models']['dtype'],
            'job_id': os.environ['SLURM_JOB_ID'], 'restart': os.environ.get('SLURM_RESTART_COUNT', '0'),
            'smoke_only': os.environ.get('K2_SMOKE') == '1',
            'torch': torch.__version__, 'cuda': torch.version.cuda,
            'gpu': torch.cuda.get_device_name(0)}, out / 'launch.json')
print('Spec, seed, data hash, frozen inputs and A100/bf16 preflight PASS', flush=True)
PY
nvidia-smi --query-gpu=timestamp,index,uuid,utilization.gpu,utilization.memory,memory.used,memory.total,power.draw --format=csv -l 60 > "$ATTEMPT/gpu.csv" &
monitor=$!
if [[ ${K2_SMOKE:-0} == 1 ]]; then
    # Isolated two-step run: exercise optimizer updates and the adapter save/reload check, never a real seed directory.
    python scripts/train_lora.py --run-spec "$RUN_SPECS" --max-examples 256 --out-dir "$ATTEMPT/smoke-run"
    python - <<'PY'
import json
import math
import os
from pathlib import Path
p = Path(os.environ['ATTEMPT']) / 'smoke-run'
manifest = json.loads((p / 'manifest.json').read_text())
steps = [json.loads(line) for line in (p / 'train_log.jsonl').read_text().splitlines()]
assert (p / 'DONE').is_file() and manifest['optimizer_steps'] == 2
assert manifest['n_missing_images_dropped'] == 0
assert len(steps) == 2 and all(math.isfinite(step['loss']) for step in steps)
assert all(step['examples_per_s'] > 0 and step['peak_mem_gb'] > 0 for step in steps)
print('Real-model forward/backward, optimizer, logging, adapter save/reload: PASS', flush=True)
PY
    printf 'PASS %s\n' "$(date -Is)" > "$ATTEMPT/PASS"
else
    [[ $SLURM_JOB_NAME == "${K2_RUN_ID}_train" ]] || { echo 'Training job name must end in _train'; exit 2; }
    # Sourcing retains EXIT cleanup and the existing runner's signal forwarding/requeue behavior.
    set +e
    source scripts/run_train.sh
fi
