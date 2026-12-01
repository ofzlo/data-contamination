#!/bin/bash
#SBATCH -J setup_hf_cli
#SBATCH -A grp_yyang305
#SBATCH -p htc
#SBATCH --qos=public
#SBATCH -t 00:10:00
#SBATCH -c 2
#SBATCH --mem=4G
#SBATCH --exclude=sc006
#SBATCH --chdir=/scratch/kchanda3/nlp_contam/data-contamination
#SBATCH -o outputs/logs/setup_hf_cli_%j.log
set -eo pipefail
export PYTHONNOUSERSITE=1
unset PYTHONPATH PYTHONHOME
module purge
module load mamba/latest
source activate "$HOME/.conda/envs/nlp-contam-cpu"
source scripts/hpc/project_hf.env
python -m venv ../.envs/hf-cli
../.envs/hf-cli/bin/python -m pip install 'huggingface_hub==0.35.3'
../.envs/hf-cli/bin/huggingface-cli version
