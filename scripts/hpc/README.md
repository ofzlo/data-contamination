# Sol jobs for K-1

All jobs charge `grp_yyang305`, use `htc`, and exclude the agent node `sc006`.
Environment/K-1 jobs use `public` QOS; the tiny GPU smoke test uses `debug`.
Environment creation, imports, tests, manifest checks, builds and hashes run only in batch jobs.
The scripts use the confirmed repository at `/scratch/kchanda3/nlp_contam/data-contamination`.

## Environments

- `~/.conda/envs/nlp-contam-cpu`: data preparation, K-1, tests, CPU metrics and analysis; includes Java for SPICE and spaCy (not its optional English model).
- `~/.conda/envs/nlp-contam-gpu`: CUDA PyTorch, Transformers, PEFT and Accelerate for training, generation, scoring and detectors. Installation uses a CPU node; CUDA runtime compatibility still needs a short GPU smoke test before training.

Definitions are in `environments/{cpu,gpu}.yml`. Existing environments are never modified;
if creation fails after writing a prefix, preserve the failed logs and use a new prefix on retry.
Resolved environment exports, pip versions and import-test results are saved under
`outputs/checks/env_<array-job-id>_<task>/`. Task 1 additionally runs the K-1 builder/manifest tests.

## Submit from the repository root

```bash
mkdir -p outputs/logs
env_job=$(sbatch --parsable scripts/hpc/setup_envs.sbatch)
prep_job=$(sbatch --parsable --dependency=afterok:${env_job}_1 scripts/hpc/k1_prepare.sbatch)
sbatch --dependency=afterok:${prep_job} scripts/hpc/k1_check.sbatch
```

Native `sbatch` submission was explicitly authorized because Voyager has no Sol submission
token configured and its CPU template cannot carry the required resource directives.
Do not rerun setup against an existing environment. Array tasks 1 and 2 build CPU and GPU
environments respectively, with 4 CPUs, 16 GiB and a 2-hour ceiling each. These are initial
bootstrap limits, not measured workload sizing; use accounting results to refine later jobs.
K-1 uses 2 CPUs, 16 GiB and a 30-minute ceiling. Input preparation uses 2 CPUs, 2 GiB and
10 minutes; it normalizes existing annotations, creates non-destructive symlink views, and
extracts only the 1,000 exposed COCO images. With environments already installed, start at
`prep_job=$(sbatch --parsable scripts/hpc/k1_prepare.sbatch)` instead of recreating them.
After installation has completed, rerun read-only validation (without recreating or modifying an
environment) with `sbatch --array=1 --export=ALL,ENV_CHECK_ONLY=1 scripts/hpc/setup_envs.sbatch`
for CPU, or `--array=2` for GPU. Jobs disable user-site packages and inherited Python paths.
Once GPU imports pass, submit `sbatch scripts/hpc/gpu_smoke.sbatch` for a tiny A100 CUDA/bf16
runtime check (no weights or training). It charges the same account, uses `htc` / `debug`,
and records results in `outputs/checks/gpu_smoke_<job-id>/`.

K-1 reads frozen inputs from `data/`, shared references from the sibling `26f-CSE576/`, and
writes new artifacts only into this repository's `outputs/`. It fails on missing inputs
without regenerating frozen manifests. The dataset must already have the configured normalized
annotations and LLaVA image/data layout; `scripts/setup.sh` is intentionally not invoked because
it downloads data and regenerates manifest inputs.

The six required condition/dose data files must each occur exactly once in the reference list
and pass raw-byte SHA-256 verification. All 17 requested specs must point to the verified files
and record their hashes. Checks run from the repository root, matching the manifest's paths.
Evidence and exit status go into `outputs/checks/k1_<job-id>/`; only complete success writes `PASS`.
A failed check leaves training blocked; report mismatches to Minho. These scripts never submit training.

## Hugging Face downloads (prepared, not started)

See `HF_DOWNLOADS.md`. `pull_missing_images.sbatch` reuses existing COCO/GQA/TextVQA archives and
fetches missing image archives with `huggingface-cli`; `pull_base_model.sbatch` fetches the base
model and processor. `project_hf.env` places all HF/model/Xet/temp caches under the parent project
root's `.cache/huggingface/`, never home, and is also sourced by `k2_checks.sbatch`.
Downloads alone do not assemble the training image root or resolve the reported test failures.

## Extended checks (report failures; no repairs or training)

`sbatch scripts/hpc/k2_checks.sbatch` runs a three-task CPU array: the full non-GPU suite in
each mamba environment, then five-run image/model/provenance/storage checks plus five Slurm
`--test-only` validations. It operates offline, assumes pristine sources, and writes evidence to
`outputs/checks/k2_checks_<array-id>_<task>/`. Missing inputs or failed tests produce a nonzero exit;
blocked model tests and skipped optional dependencies are not counted as passed. No GPUs or
training runs are allocated by this array. Latest report: `outputs/checks/k2_checks_2377426_REPORT.md`.

## Monitor

```bash
squeue -u "$USER" -o '%.20i %.14j %.12a %.10P %.10T %.10M %R'
sacct -j <job-id> --format=JobID,State,ExitCode,Elapsed,ReqMem,MaxRSS,NodeList
```

Read the corresponding `outputs/logs/k1_*.log` and `outputs/checks/` evidence for the first error.
Keep failed logs. Do not cancel or requeue jobs automatically.

Site references: https://docs.rc.asu.edu/mamba and https://docs.rc.asu.edu/partitions-and-qos .


## K-2 training and analysis logs

`k2_train.sbatch` initializes the isolated GPU environment and project-local **offline** model cache,
then sources the existing resumable `scripts/run_train.sh`. It permits only the five requested new
seeds. Each real job must be named `<run_id>_train` to retain the runner's signal/checkpoint/requeue
behavior. Resources match the existing recipe: one full A100 80GB, 4 CPUs, 40 GiB host RAM, 8 hours
per resumable allocation, `grp_yyang305` / `public`; sc006 is excluded. No missing-image overrides.

Before the five runs, isolated smoke job `2377928` trained 256 real examples for two optimizer
steps and passed adapter export/reload and finite-loss/logging checks (2m16s, peak allocated GPU
memory 35.51 GiB). Smoke artifacts live under `outputs/training/G2_Paired_d1_s2/2377928/restart_0/`,
not the real seed checkpoint directory. It does not measure the full dataset's worst-case memory
or replace the required cross-server comparison. Data readiness remains `2377827_3` (PASS).

Submit a real run after preflight succeeds:

```bash
sbatch --job-name=G2_Paired_d1_s2_train --export=ALL,K2_RUN_ID=G2_Paired_d1_s2,K2_SMOKE=0 scripts/hpc/k2_train.sbatch
```

### Persisted evidence (all paths relative to this repository)

- `outputs/logs/<run_id>_train_<job_id>.log`: combined stdout/stderr and tracebacks, appended across
  requeues; includes start/end, image/provenance failures, checkpoint/resume events and step summaries.
- `outputs/training/<run_id>/<job_id>/restart_<n>/`: separate evidence for each allocation attempt:
  `launch.json` (seed recipe, hashes, GPU/CUDA/Torch and scheduler IDs), unchanged run spec,
  manifest lock, data-readiness report, package versions, source/config archive and its SHA-256,
  scheduler resource record, GPU/driver inventory, `exit_code`, and `gpu.csv` utilization/memory/power
  samples every 60 seconds. No environment-variable dump or credentials are logged.
- `data/ckpt/<run_id>/train_log.jsonl`: optimizer-step loss, both group learning rates, step time,
  examples/tokens and throughput, peak allocated GPU memory, and resume segment. On resume the
  trainer removes records newer than the saved checkpoint, avoiding duplicate/redone steps.
- `data/ckpt/<run_id>/train.log`: timestamped training/checkpoint/resume history.
- `data/ckpt/<run_id>/manifest.json`: final full recipe/environment and frozen-input provenance,
  dataset/spec/model/adapter hashes, counts, final loss, timings and resume segments.
- `data/ckpt/<run_id>/adapter/` and `DONE`: verified adapter and completion marker; DONE is written
  only after the adapter loads successfully. Rolling optimizer checkpoints are removed by the
  existing recipe after successful completion, not training logs or the final adapter.

A missing `exit_code` after a hard node failure is not success; consult Slurm accounting and the
last durable checkpoint. GPU CSV samples are coarse utilization evidence, not a profiler. No
validation/CIDEr/SPICE is computed during training; K-3/K-4 generation and scoring remain separate.
Do not pool cross-server results until the guideline's numerical comparison passes.
The Voyager templates consulted are marked draft; live account, QOS and node details were checked.
