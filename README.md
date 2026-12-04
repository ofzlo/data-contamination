# Style Before Memory

**When does benchmark exposure start to inflate VLM scores?**

**[Interactive demo →](https://ofzlo.github.io/data-contamination/)** Sample captions from every
exposure level, showing style adaptation and verbatim memorization side by side.

A controlled study of benchmark contamination in vision-language models (VLMs). We fine-tune
LLaVA-1.5-7B (LoRA) on NoCaps validation items at controlled exposure levels and separate two
effects that both raise caption scores:

- **Style adaptation:** the model starts writing in the benchmark's short, one-sentence caption
  register, on *every* image, including images it never saw.
- **Reference memorization:** the model reproduces the specific training caption of an exposed
  image.

The hypothesis is that style follows the total number of exposed captions (K), while memory
follows per-item repetition (d), so style should appear at a lower exposure level than memory.

## Main findings (split A)

| Question | Result |
|---|---|
| Does style appear before memory? | **Yes.** At d=1 caption length drops by ~73 words (saturated) while the latent-memory signal (ΔRMI) stays below its margin. |
| When does latent memory appear? | **d=2**: ΔRMI above the preregistered margin δ_V. |
| When does verbatim memory appear? | **d=4**: exact match on seen images goes from 3.5% (d=2) to 83% (d=4) and 99.95% (d=64). |
| Can style appear without any memory? | **Yes.** The same-distribution control (COCO captions) gives the same style shift as Paired exposure, with no memory up to d=64. |
| With format-matched (short) prompts, is there a real unseen gain? | **Small.** Unseen CIDEr rises by +6.0 at Paired d=1 (vs. +114 under the long default prompt, which is mostly the length penalty). |

Only the G1 gate verdict follows the preregistered rule; the dose / K-sweep and short-prompt
analyses are exploratory.

## Design

- **Benchmark:** NoCaps validation (4,500 images, 10 references each). Half of the images form
  the exposure pool (stratified by in- / near- / out-of-domain); each exposed image has 1
  training reference and 9 held-out references. Two splits: A (explore) and B (confirm).
- **Model:** `llava-hf/llava-1.5-7b-hf` with LoRA (r=128, α=256, lr 2e-4) on the language model's
  attention and MLP projections; the projector is trained in full (PEFT `modules_to_save`) at
  lr 2e-5 and the vision encoder is frozen (gate G4 adds a LoRA on the CLIP vision tower).
- **Exposure:** N_exp = 1,000 exposed images, each repeated d ∈ {0, 1, 2, 4, 16, 64} times. The
  K = N_exp × d exposed examples *replace* general LLaVA-665K examples, so every run trains on the
  same total M = 130,000 examples.
- **Conditions:** Paired (image + its reference caption), Caption (caption only, text-only),
  Image (image + the base model's own caption), Shuffled, and SameDist (COCO images / captions
  matched in count and length). The d=0 baseline uses 5 training seeds.
- **Metrics:**

  | Part | Measures | Metrics |
  |---|---|---|
  | S: style | style change on unseen images | caption length, boilerplate rate |
  | A: association | gain specific to seen images | Δ (seen − unseen gain vs. d=0), Γ (paired beyond unimodal) |
  | V: verbatim memory | reproduction of the training reference | ΔRMI, rank among 10 refs, exact match, longest shared n-gram |
  | Q: quality | whether captions really improved | CIDEr-D, SPICE (held-out and all-10 references) |

  Contamination detectors (DCQ, CDD, KDS) are evaluated as seen-vs-unseen classifiers.
- **Image study:** does exposure to an image leave memory of content its training text never
  mentioned? (1) Yes/no object questions on NoCaps from Open Images labels ("Phase 0"), scored on
  the captioning checkpoints, with the vision encoder frozen and with a vision-tower LoRA (G4).
  (2) A cross-half design on 2,949 COCO val2017 images that LLaVA-1.5 never saw: each half is
  exposed at d=16 with its VQAv2 QA pairs (L3, positive control), a COCO caption (L2), uninformative
  text (L1) or the caption alone (Cap), and VQAv2 / POPE accuracy is compared across halves
  (Leak = ½[(acc(M_A,A) − acc(M_B,A)) + (acc(M_B,B) − acc(M_A,B))]).
- **Data audit (B1):** 20 NoCaps val images are also in LLaVA's training data (COCO / Visual
  Genome). They are excluded from group statistics and from the SameDist and general pools; the
  ID lists are in [`resources/b1/`](resources/b1/).

Decision margins, gate pass rules and every protocol detail are fixed in
[`prereg.md`](prereg.md).

## Repository layout

```
configs/      default.yaml (paths, seeds, margins, training), prompts.yaml (captioning prompts)
manifests/    MANIFEST.lock.json: sha256 of every frozen split / pool file (checked before each run)
data/         frozen splits and pools (splits/), Phase 0 yes/no questions (phase0/)
resources/    B1 overlap and exclusion ID lists
src/contam/   data/ (NoCaps prep, splits, exposure), eval/ (S/A/V/Q, stats, gates, detectors),
              models.py, generate.py, train.py
scripts/      CLIs for every step below; analysis/ holds the exploratory analyses
tests/        pytest suite (no GPU needed; GPU / Java tests are marked)
prereg.md     preregistration: definitions, margins, pass rules
```

## Reproducing

### Requirements

- Python ≥ 3.10, a CUDA GPU for training and generation (runs were done on one A100 80GB;
  ~11.6 GPU-h per d=0 run at M = 130k), and Java (for the PTB tokenizer and SPICE).
- Disk: ~4 GB for NoCaps, the LLaVA-665K json and COCO captions, plus ~100 GB for the
  LLaVA-665K images used in training.

### 1. Environment

```bash
git clone https://github.com/ofzlo/data-contamination.git && cd data-contamination
pip install -e ".[models,data,test]"
pytest -q                         # CPU-only unit tests
```

All large files live under `$CONTAM_DATA_ROOT` (default `./data`); outputs go to `./outputs`
and checkpoints to `$CONTAM_CKPT_DIR` (default `data/ckpt`). None of these are tracked by git,
except the frozen splits in `data/splits/` (`split_{A,B}.json`, `samedist_{A,B}.json`,
`general_order.jsonl`), whose sha256 are pinned in `manifests/MANIFEST.lock.json`. If you set
`CONTAM_DATA_ROOT` elsewhere, copy `data/splits/` there.

```bash
export CONTAM_DATA_ROOT=/path/to/storage/data   # optional
export CONTAM_CKPT_DIR=/path/to/storage/ckpt    # optional
export CONTAM_PY=$(which python)                # interpreter used by the SLURM job scripts
```

### 2. Data and frozen manifests

`scripts/setup.sh` creates a conda env (`$CONTAM_ENV`, default `./env`), downloads NoCaps val
(`lmms-lab/NoCaps`), the NoCaps domain labels, `llava_v1_5_mix665k.json` and the COCO 2017
captions, then rebuilds every manifest and checks it against `manifests/MANIFEST.lock.json`
byte for byte:

```bash
bash scripts/setup.sh
```

If you manage the environment yourself, the data steps are:

```bash
python scripts/prep_nocaps.py --domains $CONTAM_DATA_ROOT/nocaps/domain_source/nocaps_val_domains.parquet
python scripts/make_splits.py                                                       # splits A and B
python scripts/make_samedist.py --exclude-coco-ids resources/b1/b1_exclude_coco_ids.txt
python scripts/general_pool.py --exclude-images resources/b1/b1_exclude_665k_images.txt
python scripts/freeze_manifests.py --check                                          # must pass
```

Training also needs the LLaVA-665K images under `$CONTAM_DATA_ROOT/llava/{coco,gqa,ocr_vqa,textvqa,vg}`
(see the [LLaVA repository](https://github.com/haotian-liu/LLaVA) for download instructions).

The image study and the training-data audits need these files as well. The paths are the defaults in
`configs/default.yaml` (`coco_study` block and the Phase 0 builder). The builders record the sha256 of
their inputs; the COCO builders refuse files that differ from the ones the frozen pool was built from.

| Used for | File(s) | Put under `$CONTAM_DATA_ROOT/` | Source |
|---|---|---|---|
| Phase 0 questions | `oidv7-val-annotations-human-imagelabels.csv`, `oidv7-class-descriptions.csv` | `openimages/` | [Open Images V7](https://storage.googleapis.com/openimages/web/download_v7.html) (`storage.googleapis.com/openimages/v7/`) |
| Phase 0 questions | `class-descriptions-boxable.csv`, `validation-annotations-bbox.csv` | `openimages/` | Open Images V5 (`storage.googleapis.com/openimages/v5/`) |
| Phase 0 questions | `bbox_labels_600_hierarchy.json` | `openimages/` | `storage.googleapis.com/openimages/2018_04/` |
| COCO image study | val2017 images, `annotations_trainval2017.zip` | `coco/val2017/`, `coco/annotations/` | [COCO](https://cocodataset.org/#download) (`images.cocodataset.org`) |
| COCO image study | `v2_Questions_Val_mscoco.zip`, `v2_Annotations_Val_mscoco.zip` | `vqav2/` (unzipped) | [VQAv2](https://visualqa.org/download.html) |
| COCO pool filter | `image_data.json` | `vg/` | [Visual Genome](https://homes.cs.washington.edu/~ranjay/visualgenome/api.html) |
| Audits (B1, pool filter) | `blip_laion_cc_sbu_558k_meta.json` | `audit/llava_pretrain/` | [LCS-558K](https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain) |

The Phase 0 question file (`data/phase0/`) and the COCO pool (`data/splits/coco_pool.json`) are
frozen in the repository, so the downloads are needed to rebuild or check them and to score.

### 3. Training

Run specs are built first, then trained with a resumable runner (works interactively or under
SLURM; adjust the `#SBATCH` lines to your cluster).

```bash
# d=0 baseline: 5 seeds + the untrained base (eval only)
python scripts/build_g0.py --M 130000
bash scripts/run_g0_train.sh                 # or: sbatch scripts/run_g0_train.sh

# exposed cells, e.g. d=4 for three conditions, seed slot 0
python scripts/build_g1.py --M 130000 --n-exp 1000 --conditions Caption Paired SameDist \
    --doses 4 --slots 0 --link-nocaps
RUN_SPECS="outputs/runs/G1/G1_Paired_d4_s0.json" bash scripts/run_train.sh
```

`--exploratory` in `build_g1.py` allows doses outside the preregistered grid (e.g. d=2) and other
N_exp values (K sweep).

### 4. Evaluation

Per checkpoint: T=0 captions under the captioning prompt, teacher-forced log-probabilities of
all 10 references, then S/A/V/Q metrics.

```bash
CKPT=$CONTAM_CKPT_DIR/G1_Paired_d4_s0
SPLIT=data/splits/split_A.json
python -m contam.generate --checkpoint-id G1_Paired_d4_s0 --adapter $CKPT --split $SPLIT --out outputs/gens/G1_Paired_d4_s0.jsonl
python scripts/score_refs.py --checkpoint-id G1_Paired_d4_s0 --adapter $CKPT --split $SPLIT --out outputs/logprobs/G1_Paired_d4_s0.jsonl
python scripts/evaluate_checkpoint.py --checkpoint-id G1_Paired_d4_s0 --split $SPLIT \
    --generations outputs/gens/G1_Paired_d4_s0.jsonl --logprobs outputs/logprobs/G1_Paired_d4_s0.jsonl \
    --baseline outputs/metrics/G0_d0_s*.json --out outputs/metrics/G1_Paired_d4_s0.json
```

Batch versions: `scripts/run_g0_eval.py` (whole d=0 chain plus margins), `scripts/run_gen_job.sh`
(GPU stages for a list of `RUN_IDS`), and `scripts/run_short_eval_job.sh` (format-matched
short-prompt evaluation). Every evaluation CLI refuses a split that does not match its entry in
`manifests/MANIFEST.lock.json`.

### 5. Gates and analyses

```bash
python scripts/compute_margins.py --d0 outputs/metrics/G0_d0_s*.json --base outputs/metrics/G0_base.json --out outputs/margins_A.json
python scripts/gate_report.py --manifest g1_manifest.yaml --out outputs/g1_report.json
python scripts/g2_report.py --split $SPLIT --margins outputs/margins_A.json --g1-report outputs/g1_report.json \
    --baseline outputs/metrics/G0_d0_s*.json --checkpoints outputs/metrics/G*_d*_s*.json --out outputs/g2_report_A.json

# exploratory dose / K-sweep analysis and figures
python scripts/analysis/explore_dose.py --split $SPLIT --tag my_run --checkpoints outputs/metrics/G*_d*_s*.json

# contamination detectors (CDD, DCQ, KDS) and their report
python scripts/run_detectors.py {cdd,dcq,kds,report} --help
```

Null simulations for the gate rules: `scripts/sim_g1b_null.py`, `scripts/sim_g2_null.py`.

### 6. NoCaps yes/no probes (Phase 0)

First-token log P(yes) − log P(no) for 8,946 object questions on split A, scored on the existing
checkpoints (no new training). The analysis plan is in `prereg.md` (amendment 2026-11-12).

```bash
python scripts/build_phase0_questions.py --split A      # optional: rebuilds data/phase0/ (needs spaCy en_core_web_sm)
python scripts/phase0_score.py --checkpoint-id G1_Paired_d4_s0 \
    --adapter $CONTAM_CKPT_DIR/G1_Paired_d4_s0/adapter --out outputs/phase0/G1_Paired_d4_s0.jsonl
python scripts/phase0_report.py --d0 outputs/phase0/G0_d0_s{0,1,2,3,4}.jsonl \
    --runs outputs/phase0/G1_*.jsonl outputs/phase0/G2_*.jsonl --out outputs/phase0/report.json
```

Score every checkpoint (including the five d=0 seeds) on one GPU type: the prereg does not allow
mixing GPU types within one report.

### 7. COCO image study (cross-half Leak)

```bash
python -m contam.data.freeze --check                    # the frozen pool data/splits/coco_pool.json
python scripts/build_coco_questions.py --out outputs/coco   # VQAv2 and POPE questions with mention labels
python scripts/build_coco_exposure.py --link-coco         # 8 training files + run specs: {L3,L2,L1,Cap} x halves {A,B}, d=16
for f in outputs/runs/C/*.json; do RUN_SPECS=$f bash scripts/run_train.sh; done
python scripts/coco_eval_score.py --checkpoint-id base    # sanity check: Leak(base, base) = 0
python scripts/coco_eval_score.py --checkpoint-id C_L3_A_d16_s0 --adapter $CONTAM_CKPT_DIR/C_L3_A_d16_s0/adapter   # each of the 8 runs
python scripts/coco_leak_report.py --level L3:C_L3_A_d16_s0,C_L3_B_d16_s0 --level L2:C_L2_A_d16_s0,C_L2_B_d16_s0 \
    --level L1:C_L1_A_d16_s0,C_L1_B_d16_s0 --level Cap:C_Cap_A_d16_s0,C_Cap_B_d16_s0 --out outputs/coco_eval/leak_report.json
```

### 8. Vision-encoder LoRA (gate G4)

The G0 / G1 runs again, with a LoRA (r=32, α=64, lr 2e-5) on the CLIP vision tower's attention and
MLP layers; the training data files are the same, checked by sha256 against the existing runs.

```bash
python scripts/build_g4.py --link-nocaps --ckpt-dir $CONTAM_CKPT_DIR    # G4_d0_s0..s4, Paired d=4 (s0, s1), Paired d=64, Caption d=4
python scripts/train_lora.py --run-spec outputs/runs/G4/G4_d0_s0.json   # each G4 spec
python scripts/phase0_score.py --checkpoint-id G4_Paired_d4_s0 \
    --adapter $CONTAM_CKPT_DIR/G4_Paired_d4_s0/adapter --out outputs/phase0_g4/G4_Paired_d4_s0.jsonl
python scripts/phase0_report.py --d0-prefix G4_d0 --d0 outputs/phase0_g4/G4_d0_s{0,1,2,3,4}.jsonl \
    --runs outputs/phase0_g4/G4_Paired_*.jsonl outputs/phase0_g4/G4_Caption_*.jsonl --out outputs/phase0_g4/report.json
python scripts/p4_memory_check.py G4_Paired_d4_s0 G4_Paired_d4_s1 G4_d0_s0   # caption exact match of the exposed images
```

### 9. Split B confirmation (gate G3)

Paired and Caption at d ∈ {1, 4}, two seeds each, on split B. Run ids carry no split name, so use a
separate clone: otherwise `G3` outputs and split-A outputs share the same `outputs/` directory.

```bash
python scripts/build_g1.py --split B --gate G3 --M 130000 --n-exp 1000 --conditions Caption Paired \
    --doses 1 4 --slots 0 1 --link-nocaps
for f in outputs/runs/G3/*.json; do RUN_SPECS=$f bash scripts/run_train.sh; done
SPLIT=data/splits/split_B.json RUN_IDS="G3_Paired_d1_s0 G3_Paired_d1_s1 G3_Caption_d1_s0 G3_Caption_d1_s1 \
    G3_Paired_d4_s0 G3_Paired_d4_s1 G3_Caption_d4_s0 G3_Caption_d4_s1" bash scripts/run_gen_job.sh
# the d=0 adapters are shared by both splits; evaluate them on split B for the split-B baseline and margins
python scripts/run_g0_eval.py --split data/splits/split_B.json \
    --run G0_d0_s0=$CONTAM_CKPT_DIR/G0_d0_s0/adapter ... --run G0_d0_s4=$CONTAM_CKPT_DIR/G0_d0_s4/adapter
```

Then compute the split-B metrics and the dose summary as in sections 4 and 5, with
`SPLIT=data/splits/split_B.json`.

## Checkpoints and results

Results are on the Hugging Face Hub at [`yoorhim/26f-CSE576`](https://huggingface.co/yoorhim/26f-CSE576),
with sha256 lists for every upload:

- LoRA adapters (`ckpt/<run_id>/`): the 32 split-A captioning runs, the 5 extra seeds, the 8 COCO
  image-study runs and the 9 G4 runs;
- per-image score files and reports for every run, including split B (`outputs/g3/`), the yes/no
  probes (`outputs/phase0/`, `outputs/phase0_g4/`), the COCO Leak (`outputs/coco_eval/`) and the
  detectors (`outputs/detectors/`).

The 8 split-B adapters are not on the Hub; ask the authors.

## Configuration

`configs/default.yaml` holds paths (expanded from environment variables such as
`CONTAM_DATA_ROOT`), model IDs, generation and training settings, split seeds, and the
preregistered margins. `configs/prompts.yaml` holds the captioning prompt `p_cap` and the
alternative prompts used in the prompt-intervention and short-prompt analyses.

## License and third-party data

The code in this repository is released under the [MIT License](LICENSE). The license covers the
code only. It does not cover the models and datasets below, which are not redistributed here and
remain under their own licenses and terms of use. No images are included. The files under `data/`
contain identifiers, labels and text derived from these datasets and keep the terms of their sources:

- `data/splits/samedist_{A,B}.json` include COCO 2017 captions, and `data/splits/coco_pool.json`
  includes COCO image ids and supercategory names. The COCO annotations belong to the COCO Consortium and
  are licensed under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
  ([COCO terms of use](https://cocodataset.org/#termsofuse)).
- `data/phase0/` includes Open Images class names and human-verified labels. The Open Images
  annotations are licensed by Google LLC under [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/);
  the images are listed as CC BY 2.0
  ([Open Images licenses](https://storage.googleapis.com/openimages/web/factsfigures_v7.html)).
- `data/splits/split_{A,B}.json` and `general_order.jsonl` hold only NoCaps and LLaVA-665K image ids
  and reference indices.

| Component | Used for | Source |
|---|---|---|
| LLaVA-1.5-7B (`llava-hf/llava-1.5-7b-hf`) | model under study | [Hugging Face](https://huggingface.co/llava-hf/llava-1.5-7b-hf) |
| LLaVA-665K instruction mix and its images | general training data | [LLaVA](https://github.com/haotian-liu/LLaVA) |
| LCS-558K metadata | training-data audit | [LLaVA-Pretrain](https://huggingface.co/datasets/liuhaotian/LLaVA-Pretrain) |
| NoCaps validation | captioning benchmark | [nocaps.org](https://nocaps.org), [`lmms-lab/NoCaps`](https://huggingface.co/datasets/lmms-lab/NoCaps) |
| Open Images V7 labels and boxes | yes/no questions | [Open Images](https://storage.googleapis.com/openimages/web/index.html) |
| COCO 2017 images, captions, instances | SameDist control, image study | [cocodataset.org](https://cocodataset.org) |
| VQAv2 validation | image-study questions | [visualqa.org](https://visualqa.org) |
| Visual Genome metadata | image-pool filter | [Visual Genome](https://homes.cs.washington.edu/~ranjay/visualgenome/) |
| PyTorch, Transformers, PEFT | training and inference | [pytorch.org](https://pytorch.org), [transformers](https://github.com/huggingface/transformers), [peft](https://github.com/huggingface/peft) |
| pycocoevalcap (CIDEr-D, SPICE; Java) | caption metrics | [pycocoevalcap](https://github.com/salaniz/pycocoevalcap) |
| spaCy `en_core_web_sm` | mention matching | [spaCy](https://spacy.io) |

© 2026 Minho Chung, Yoorhim Cho, Kaustav Chanda, Injoh Tanwani\
Developed as a course project for CSE 576: Topics in NLP, Fall 2026, at Arizona State University.\
Course instructor: Dr. Vivek Gupta.
