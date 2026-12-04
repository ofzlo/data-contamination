#!/usr/bin/env python
"""P4 memory check (prereg P4 amendment, item 5: reported, not deciding). Did exposure produce caption memory
in the vision-LoRA runs?

For each checkpoint this generates greedy p_cap captions (``contam.generate.run_generation``, batch 16,
300 new tokens) for the split's N_exp = 1,000 exposed images. It then reports the exact-match rate and
the mean longest shared n-gram against each image's training reference (``contam.eval.memory``, the G1
definitions). The G1 frozen-encoder runs reached exact match 0.83 at Paired d=4 (Sol).

Example:
    CUDA_VISIBLE_DEVICES=7 python scripts/p4_memory_check.py G4_Paired_d4_s0 G4_Paired_d4_s1 G4_d0_s0
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from contam.config import load_config, load_prompts, read_json, read_jsonl
from contam.data.nocaps import ImageLoader, load_annotations
from contam.eval.evaluate import load_seen_definition
from contam.eval.memory import exact_match, longest_shared_ngram


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--split", default="data/splits/split_A.json")
    ap.add_argument("--out-dir", default="outputs/memory")
    args = ap.parse_args(argv)
    cfg = load_config()

    from contam.generate import run_generation
    from contam.models import HFVLM

    split = read_json(args.split)
    ann = load_annotations(cfg["paths"]["annotations"])
    seen = sorted(load_seen_definition(cfg, split, ann)["image_ids"])
    by_id = {int(a["image_id"]): a for a in ann}
    train = {i: by_id[i]["refs"][split["train_ref_idx"][str(i)]] for i in seen}
    prompt = load_prompts()["caption"]
    out = Path(args.out_dir)
    out.mkdir(parents=True, exist_ok=True)
    loader = ImageLoader(ann, cfg["paths"]["images_dir"])
    summary = {}
    for run in args.runs:
        path = out / f"{run}.caption.jsonl"
        vlm = HFVLM(cfg["models"]["main"], adapter=str(Path(cfg["paths"]["ckpt_dir"]) / run / "adapter"), dtype=cfg["models"]["dtype"], end_token=cfg["models"]["end_token"])
        run_generation(vlm, loader, seen, "caption", prompt, path, run, temperature=0.0, batch_size=16, max_new_tokens=300)
        caps = {int(r["image_id"]): r["caption"] for r in read_jsonl(path)}
        em = np.mean([exact_match(caps[i], train[i]) for i in seen])
        lsn = np.mean([longest_shared_ngram(caps[i], train[i]) for i in seen])
        words = np.mean([len(caps[i].split()) for i in seen])
        summary[run] = {"n_seen": len(seen), "exact_match_train": float(em), "lsn_train_mean": float(lsn), "mean_words": float(words)}
        print(f"{run}: exact match {em:.3f}, mean longest shared n-gram {lsn:.1f} words, mean words {words:.1f} (seen {len(seen)})", flush=True)
        del vlm
        import torch

        torch.cuda.empty_cache()
    (out / "summary.json").write_text(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
