#!/bin/bash
#SBATCH --job-name=k1_check
#SBATCH --account=grp_yyang305
#SBATCH --partition=htc
#SBATCH --qos=public
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --exclude=sc006
#SBATCH --chdir=/scratch/kchanda3/nlp_contam/data-contamination
#SBATCH --output=/scratch/kchanda3/nlp_contam/data-contamination/outputs/logs/k1_check_%j.log
set -eo pipefail
[[ -n ${SLURM_JOB_ID:-} && ${SLURM_JOB_NAME:-} == k1_check ]] || { echo 'Run only as the k1_check SBATCH job'; exit 1; }
[[ $(hostname -s) != sc006 ]] || { echo 'Refusing work on the agent node'; exit 1; }
REPO=/scratch/kchanda3/nlp_contam/data-contamination
cd "$REPO"
export SHARED=/scratch/kchanda3/nlp_contam/26f-CSE576
export CONTAM_DATA_ROOT="$REPO/data"
export CONTAM_OUTPUTS="$REPO/outputs"
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-2}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS
export PYTHONUNBUFFERED=1
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
EVIDENCE="$REPO/outputs/checks/k1_${SLURM_JOB_ID}"
mkdir -p "$EVIDENCE"
exec > >(tee -a "$EVIDENCE/check.log") 2>&1
trap 'rc=$?; printf "%s\n" "$rc" > "$EVIDENCE/exit_code"; echo "K-1 exit=$rc at $(date -Is)"; exit "$rc"' EXIT
module purge
module load mamba/latest
source activate "$HOME/.conda/envs/nlp-contam-cpu"
REF="$SHARED/outputs/runs/data_sha256_A.txt"
[[ -r $REF ]] || { echo "Missing reference manifest: $REF"; exit 1; }
sha256sum "$REF" manifests/MANIFEST.lock.json | tee "$EVIDENCE/reference-identities.txt"
python -m contam.data.freeze --check
python - <<'PY'
from contam.config import load_config
cfg = load_config()
missing = []
for key in ('annotations', 'llava_mix', 'images_dir', 'llava_images'):
    path = cfg['paths'][key]
    print(f'{key}: {path}')
    if not path.exists():
        missing.append(f'{key}: {path}')
if missing:
    raise SystemExit('K-1 BLOCKED: missing inputs (do not regenerate frozen manifests):\n' + '\n'.join(missing))
PY
run_builder() {
    label=$1; shift
    echo "CHECKPOINT: $label start $(date -Is)"
    printf 'COMMAND: '; printf '%q ' "$@"; printf '\n'
    if "$@" | tee "$EVIDENCE/$label.stdout.log"; then
        echo 0 > "$EVIDENCE/$label.exit_code"
        echo "CHECKPOINT: $label PASS $(date -Is)"
    else
        rc=$?
        echo "$rc" > "$EVIDENCE/$label.exit_code"
        echo "CHECKPOINT: $label FAILED exit=$rc"
        return "$rc"
    fi
}
run_builder build_g2_paired_samedist python scripts/build_g1.py --split A --M 130000 --n-exp 1000 --gate G2 --conditions Paired SameDist --doses 1 --slots 0 1 2 --link-nocaps
run_builder build_g2_caption python scripts/build_g1.py --split A --M 130000 --n-exp 1000 --gate G2 --conditions Caption --doses 1 --slots 0 1
run_builder build_g1 python scripts/build_g1.py --split A --M 130000 --n-exp 1000 --gate G1 --conditions Paired SameDist Caption --doses 4 --slots 0 1 2
ls outputs/runs/G1 outputs/runs/G2 | tee "$EVIDENCE/artifacts.log"
echo "CHECKPOINT: inspecting requested spec grid"
python - <<'PY' | tee "$EVIDENCE/specs.log"
from pathlib import Path
from contam.config import file_sha256, read_json
expected = [('G2', c, 1, range(3)) for c in ('Paired', 'SameDist')]
expected += [('G2', 'Caption', 1, range(2))]
expected += [('G1', c, 4, range(3)) for c in ('Paired', 'SameDist', 'Caption')]
hashes = {}
count = 0
for gate, condition, dose, slots in expected:
    data = Path(f'outputs/runs/data/A_{condition.lower()}_d{dose}_M130000_nexp1000.json')
    if data not in hashes:
        hashes[data] = file_sha256(data)
    for slot in slots:
        run_id = f'{gate}_{condition}_d{dose}_s{slot}'
        spec = read_json(Path('outputs/runs') / gate / f'{run_id}.json')
        assert spec['run_id'] == run_id and spec['gate'] == gate, run_id
        assert spec['condition'] == condition and spec['d'] == dose, run_id
        assert spec['seed_slot'] == slot and spec['split'] == 'A', run_id
        assert spec['M'] == 130000 and spec['N_exp'] == 1000, run_id
        assert Path(spec['data']['path']).resolve() == data.resolve(), run_id
        assert spec['data']['sha256'] == hashes[data], run_id
        print(f'{run_id}: OK')
        count += 1
assert count == 17 and len(hashes) == 6
print('CHECKPOINT: all 17 requested specs and six dataset references verified')
PY
# Require all six K-1 files explicitly: --ignore-missing alone cannot establish coverage.
for condition in caption paired samedist; do
    for dose in 1 4; do
        file="outputs/runs/data/A_${condition}_d${dose}_M130000_nexp1000.json"
        [[ -s $file ]] || { echo "Missing required data: $file"; exit 1; }
        awk -v target="$file" '$2 == target {print; count++} END {if (count != 1) exit 1}' "$REF" >> "$EVIDENCE/required.sha256"
    done
done
sha256sum -c "$EVIDENCE/required.sha256" | tee "$EVIDENCE/required-hashes.log"
sha256sum -c "$REF" --ignore-missing | tee "$EVIDENCE/all-present-hashes.log"
printf 'K-1 PASS %s\n' "$(date -Is)" > "$EVIDENCE/PASS"
echo "K-1 PASS; evidence: $EVIDENCE. No training submitted."
