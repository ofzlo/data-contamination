#!/usr/bin/env python
"""Prepare P4 (gate G4): the same runs as G0 / G1, but with LoRA on the CLIP vision tower as well.
Does NOT start training.

Each G4 spec is a copy of its frozen-encoder spec from ``build_g0.py`` / ``build_g1.py``, with
three changes:
* gate ``G4``;
* run id ``G4_...`` instead of ``G0_...`` / ``G1_...``;
* a ``vision_lora`` block (``contam.train.check_vision_lora``).

The training data file, seed slot and train seed are untouched. So a G4 run differs from its base
run only in the vision LoRA. ``--ckpt-dir`` checks each data file's sha256 against the base run's
manifest (the existing adapters).

Default cells (the P4 analysis plan):
* ``G4_d0_s0..s4``;
* ``G4_Paired_d4_s0, s1``;
* ``G4_Paired_d64_s0``;
* ``G4_Caption_d4_s0``.

Example:
    python scripts/build_g4.py --link-nocaps --ckpt-dir $CONTAM_CKPT_DIR
    CUDA_VISIBLE_DEVICES=5 python scripts/train_lora.py --run-spec outputs/runs/G4/G4_d0_s0.json
"""

from __future__ import annotations

import argparse
import importlib.util
import json
from pathlib import Path

from contam.config import load_config, read_json, write_json
from contam.data.freeze import DEFAULT_LOCK
from contam.train import check_vision_lora

VISION_DEFAULT = {"r": 32, "alpha": 64, "target_modules": ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"], "lr": 2.0e-5}
CELLS_DEFAULT = ["Paired:4:0,1", "Paired:64:0", "Caption:4:0"]


def _script(name: str):
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(f"{name}.py"))
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def g4_spec(base: dict, vision: dict) -> dict:
    rid = base["run_id"]
    if not rid.startswith(("G0_d0_", "G1_")):
        raise ValueError(f"base run {rid} is not a G0 d=0 or G1 run")
    out = dict(base, gate="G4", run_id="G4_" + rid.split("_", 1)[1], base_run_id=rid, vision_lora=vision)
    return out


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default=None)
    ap.add_argument("--M", type=int, default=130000)
    ap.add_argument("--d0-slots", nargs="+", type=int, default=[0, 1, 2, 3, 4])
    ap.add_argument("--cells", nargs="*", default=CELLS_DEFAULT, help="Condition:d:slot,slot (G1 cells, split A, N_exp = exposure.n_exp)")
    ap.add_argument("--vision-r", type=int, default=VISION_DEFAULT["r"])
    ap.add_argument("--vision-alpha", type=int, default=VISION_DEFAULT["alpha"])
    ap.add_argument("--vision-lr", type=float, default=VISION_DEFAULT["lr"])
    ap.add_argument("--vision-targets", nargs="+", default=VISION_DEFAULT["target_modules"])
    ap.add_argument("--ckpt-dir", default=None, help="existing adapters: check each data sha256 against <ckpt-dir>/<base run>/manifest.json")
    ap.add_argument("--link-nocaps", action="store_true")
    ap.add_argument("--out", default=None, help="default: <outputs_dir>/runs")
    ap.add_argument("--lock", default=str(DEFAULT_LOCK))
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    out = Path(args.out) if args.out else Path(cfg["paths"]["outputs_dir"]) / "runs"
    vision = check_vision_lora({"r": args.vision_r, "alpha": args.vision_alpha, "target_modules": args.vision_targets, "lr": args.vision_lr})

    g0, g1 = _script("build_g0"), _script("build_g1")
    g0.build(cfg, args.M, out, args.lock)
    bases = [f"G0_d0_s{k}" for k in args.d0_slots]
    n_exp = int(cfg["exposure"]["n_exp"])
    for cell in args.cells:
        cond, d, slots = cell.split(":")
        slots = [int(s) for s in slots.split(",")]
        if cond in g1.NOCAPS_IMAGE_CONDITIONS:
            g1.ensure_nocaps_link(cfg, args.link_nocaps)
        g1.build(cfg, "A", [cond], [int(d)], slots, args.M, n_exp, out, "G1", args.lock)
        bases += [f"G1_{cond}_d{d}_s{k}" for k in slots]

    written = []
    for rid in bases:
        base = read_json(out / rid.split("_")[0] / f"{rid}.json")
        spec = g4_spec(base, vision)
        if args.ckpt_dir:
            man = Path(args.ckpt_dir) / rid / "manifest.json"
            if not man.exists():
                raise SystemExit(f"{man} is missing (needed to check the data of {rid})")
            want = read_json(man)["data_sha256"]
            if spec["data"]["sha256"] != want:
                raise SystemExit(f"{rid}: data sha256 {spec['data']['sha256'][:12]} differs from the trained run's {want[:12]}")
        write_json(spec, out / "G4" / f"{spec['run_id']}.json", indent=1)
        written.append({"run_id": spec["run_id"], "base_run_id": rid, "data_sha256": spec["data"]["sha256"][:12]})
    print(json.dumps({"vision_lora": vision, "runs": written, "data_checked_against": args.ckpt_dir}, indent=1))


if __name__ == "__main__":
    main()
