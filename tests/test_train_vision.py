"""P4: LoRA on the CLIP vision tower as well (run spec ``vision_lora``), CPU, tiny random LLaVA."""

import json

import pytest
import torch

from contam.train import check_vision_lora, vision_lora_key
from tests.test_train import _adapter, _run, make_data, tiny_cfg, tiny_model_dir  # noqa: F401  (fixture)

VIS = {"r": 2, "alpha": 4, "target_modules": ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"], "lr": 1e-3}


def test_check_vision_lora():
    assert check_vision_lora(None) is None
    assert check_vision_lora(dict(VIS, r="2", lr="1e-3")) == VIS
    with pytest.raises(ValueError):
        check_vision_lora({"r": 2, "alpha": 4, "lr": 1e-3})  # missing target_modules
    with pytest.raises(ValueError):
        check_vision_lora(dict(VIS, r=0))
    import re

    key = vision_lora_key(VIS)
    assert re.match(rf".*\.{key}$", "vision_tower.vision_model.encoder.layers.0.self_attn.q_proj")
    assert re.match(rf".*\.{key}$", "vision_tower.vision_model.encoder.layers.23.mlp.fc2")
    assert not re.match(rf".*\.{key}$", "language_model.model.layers.0.self_attn.q_proj")


def test_build_model_vision_lora_targets_and_ranks(tiny_model_dir):
    from contam.train import build_model, make_optimizer, trainable

    cfg = tiny_cfg(tiny_model_dir)
    pm, _ = build_model(str(tiny_model_dir), cfg["training"], "float32", 0, "cpu")
    assert not [n for n in trainable(pm) if "vision_tower" in n]  # default recipe: frozen

    pm, _ = build_model(str(tiny_model_dir), cfg["training"], "float32", 0, "cpu", VIS)
    vis = {n: p for n, p in trainable(pm).items() if "vision_tower" in n}
    assert vis and all("lora_" in n for n in vis)
    assert len(vis) == 2 * 6 * 2  # 2 CLIP layers x 6 targets x (A, B)
    qa = next(p for n, p in vis.items() if "layers.0.self_attn.q_proj.lora_A" in n)
    assert qa.shape[0] == VIS["r"]
    lm_qa = next(p for n, p in trainable(pm).items() if "language_model" in n and "q_proj.lora_A" in n)
    assert lm_qa.shape[0] == cfg["training"]["lora_r"]
    opt, _, _ = make_optimizer(pm, cfg["training"], 10, VIS)
    groups = {g["name"]: g for g in opt.param_groups}
    assert set(groups) == {"lora", "projector", "vision_lora"} and groups["vision_lora"]["initial_lr"] == VIS["lr"]
    with pytest.raises(RuntimeError, match="do not match"):
        make_optimizer(pm, cfg["training"], 10, None)


def test_train_with_vision_lora_end_to_end(tiny_model_dir, tmp_path):
    from transformers import AutoModelForVision2Seq

    from contam.models import load_lora

    data, root = make_data(tmp_path)
    cfg = tiny_cfg(tiny_model_dir)
    res_v = _run(cfg, data, root, tmp_path / "vision", run_spec={"vision_lora": VIS})
    res_f = _run(cfg, data, root, tmp_path / "frozen")
    assert res_v["status"] == res_f["status"] == "done" and res_v["config_hash"] != res_f["config_hash"]
    man = json.loads((tmp_path / "vision" / "manifest.json").read_text())
    assert man["vision_lora"] == VIS
    assert "vision_lora" not in json.loads((tmp_path / "frozen" / "manifest.json").read_text())
    ad = _adapter(tmp_path / "vision")
    vb = {k: v for k, v in ad.items() if "vision_tower" in k and "lora_B" in k}
    assert vb and any(float(v.abs().max()) > 0 for k, v in vb.items() if "layers.0." in k)  # gradient reached the ViT
    assert not any("vision_tower" in k for k in _adapter(tmp_path / "frozen"))
    merged = load_lora(AutoModelForVision2Seq.from_pretrained(tiny_model_dir), str(tmp_path / "vision" / "adapter"))
    base = AutoModelForVision2Seq.from_pretrained(tiny_model_dir)
    w0 = dict(base.named_parameters())["vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight"]
    w1 = dict(merged.named_parameters())["vision_tower.vision_model.encoder.layers.0.self_attn.q_proj.weight"]
    assert not torch.equal(w0, w1)  # the merged model's vision tower changed
