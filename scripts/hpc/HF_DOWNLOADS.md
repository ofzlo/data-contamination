# Pull missing Hugging Face assets — project-local only

Downloads completed in jobs `2377696` (OCR-VQA/VG) and `2377697` (base model).
They use `huggingface-cli download`, charge `grp_yyang305`, use CPU nodes, and exclude
agent node `sc006`. Staging and readiness checks are separate CPU jobs. No training,
data-JSON regeneration, reference-hash changes, source replacement or cleanup is performed.

Project root: `/scratch/kchanda3/nlp_contam` (the parent of the code repository).

## Download locations

- Image archives: `<project>/data/training/hf_image_archives/sanaka87/<revision>/`.
- Model cache: `<project>/.cache/huggingface/hub/`.
- HF Xet/assets/temp caches: `<project>/.cache/huggingface/{xet,assets,tmp}/`.
- Logs/exit status: `data-contamination/outputs/{logs,checks}/pull_*`.

`scripts/hpc/project_hf.env` overrides home-directed HF cache variables. Source it from the code
repository root in future training/model-check jobs too. The readiness batch script already does so.
Mamba environments remain in home as before; downloaded assets do not go there. Public repositories
need no token; if authentication is needed, use an existing `HF_TOKEN` environment value, never a
literal token in a script or command argument. No script prints credentials or runs a login command.

## Run from `/scratch/kchanda3/nlp_contam/data-contamination`

```bash
mkdir -p outputs/logs
setup=$(sbatch --parsable scripts/hpc/setup_hf_cli.sbatch)
sbatch --dependency=afterok:$setup scripts/hpc/pull_missing_images.sbatch
sbatch --dependency=afterok:$setup scripts/hpc/pull_base_model.sbatch
```

### Image tasks (at most two running concurrently)

| Task | Component | Action with current project assets |
|---|---|---|
| 1 | COCO | Reuse `../data/audit/coco-pixels/archive/train2017.zip`. |
| 2 | GQA | Reuse `../data/audit/instruction-archives/gqa/archive/gqa_images/images.zip`. |
| 3 | TextVQA | Reuse `../data/audit/instruction-archives/textvqa/archive/textvqa_train_val_images/train_val_images.zip`. |
| 4 | OCR-VQA | Download `ocr_vqa.tar`; existing content-addressed audit objects are not an assembled archive. |
| 5 | Visual Genome | Download `vg.tar`. |

If a reusable archive is absent, its task fetches the corresponding `coco.tar`, `gqa.tar`, or
`textvqa.tar` from the same pinned mirror instead. Restrict to new image downloads only with
`sbatch --array=4-5%2 scripts/hpc/pull_missing_images.sbatch`.

Source: community mirror `sanaka87/LLaVA-Instruct-150K`, pinned revision
`4a73daee7c0fd49c9fc92d3a46f80354bbdd6c16`. File names were checked against the live HF API/tree.
This is not the original publisher; image byte/pixel identity was not independently established.
The mirror's annotation JSON is **not** downloaded or substituted for the original mixture.

OCR-VQA + VG archives total approximately 23.4 GB. Downloads are whole archives, not per-image HTTP
requests. The retained local OCR-VQA object cache is deliberately left untouched. HF metadata handles
cached/resumed transfers on rerun; no `--force-download`, deletion, or overwrite of source archives is used.
These jobs have a two-hour initial ceiling each; actual network throughput is not yet measured.

### Base-model task

Downloads `llava-hf/llava-1.5-7b-hf` model shards, tokenizer and processor/config files (roughly 14 GB)
into the project-local HF **cache**, without a second `--local-dir` model copy. `--revision main`
maintains the cache's `refs/main`, which existing offline `from_pretrained(model_id)` calls need.
The CLI's returned snapshot directory records the resolved commit in the job evidence. The API
reported `b234b804b114d9e37bb655e11cbbb5f5e971b7a9` when these scripts were written; upstream main
may change before execution. No claim of model equivalence to prior Sol runs is made by downloading it.

## After downloads

`stage_k2_images.sbatch` runs `stage_k2_images.py` for `$K2_COMPONENT` (one of
`coco`, `gqa`, `textvqa`, `ocr_vqa`, `vg`). Submit after the relevant download succeeds:

```bash
sbatch --export=ALL,K2_COMPONENT=ocr_vqa scripts/hpc/stage_k2_images.sbatch
```

Staging selects only paths used by the five target runs. It rejects traversal and required
symlink/duplicate members, verifies newly staged image headers, and publishes atomically without
replacing existing files. It never uses archive `extractall` or changes training JSON.
OCR mirror members with `.gif`, `.png`, or `.jpeg` extensions map by identical image ID to the
frozen `.jpg` path; bytes are preserved without re-encoding. The trainer uses PIL format detection
and converts to RGB, not extension-based JPEG decoding. First OCR staging `2377714` stopped with
2,576 such missing paths; the extension-aware rerun is `2377776`. No training rows were renamed.
That rerun recovered 60 extension aliases but the first mirror still lacked 2,516 IDs. Supplement
`ej2/llava-ocr-vqa`, pinned at `7a1270de5f904cbb23bef1f33f927df5a5651c04`, supplies them via
`pull_ocr_supplement.sbatch` (`2377826` succeeded). Its archive is retained under
`<project>/data/training/hf_image_archives/ej2/<revision>/`. Exact `.jpg` members take precedence
over same-ID extension aliases; duplicate equally preferred members are rejected. The optional
`K2_ARCHIVE` environment variable selects a supplemental archive for staging. Existing files
are not overwritten. All 28 staging/readiness/CLI unit tests passed in that job.
After all five components finish, submit `sbatch --array=3 --time=01:00:00 scripts/hpc/k2_checks.sbatch`.
This checks all required images with full PIL decoding, frozen manifests, generated-data hashes,
run specs, offline model/processor/weight cache, checkpoint access and scheduler dry runs.
Full decoding errors are recorded in `outputs/checks/k2_checks_<job>_3/image-decode-errors.json`.
Existing plotting, freshness and synthetic-LoRA test failures are outside these data checks;
model-level GPU and cross-server checks are also separate.

For future model jobs, after changing to the code repository root:

```bash
source scripts/hpc/project_hf.env
```

## Primary sources

- Image mirror/file tree: https://huggingface.co/datasets/sanaka87/LLaVA-Instruct-150K/tree/4a73daee7c0fd49c9fc92d3a46f80354bbdd6c16
- Model tree: https://huggingface.co/llava-hf/llava-1.5-7b-hf/tree/main
- HF CLI download documentation: https://huggingface.co/docs/huggingface_hub/v0.35.3/guides/cli

The CPU environment's old CLI entrypoint was broken against its installed Hub version (initial jobs
`2377688`/`2377689` failed). `setup_hf_cli.sbatch` now creates `<project>/.envs/hf-cli` with
`huggingface_hub==0.35.3`; download scripts prepend its `bin` directory to PATH. Setup `2377695`
passed. This retains the requested legacy CLI without downgrading either compute environment.
