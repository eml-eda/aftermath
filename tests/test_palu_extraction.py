import json

import torch
from safetensors.torch import save_file

from aftermath_kv.reporting.extract_palu_bases import extract_palu_bases


def test_extract_palu_bases(tmp_path):
    model_dir = tmp_path / "model"
    output_dir = tmp_path / "factors"
    model_dir.mkdir()
    ranks = {"k": [2], "v": [3]}
    (model_dir / "palu_config.json").write_text(
        json.dumps({"layers": [ranks], "actual_ratio": 0.5})
    )

    prefix = "model.layers.0.self_attn"
    tensors = {
        f"{prefix}.k_proj.down.weight": torch.randn(2, 4),
        f"{prefix}.k_proj.up": torch.randn(1, 4, 2),
        f"{prefix}.v_proj.down.weight": torch.randn(3, 4),
        f"{prefix}.v_proj.up": torch.randn(1, 4, 3),
        f"{prefix}.o_proj.weight": torch.randn(4, 4),
    }
    save_file(tensors, model_dir / "model.safetensors")

    assert extract_palu_bases(model_dir, output_dir) == output_dir

    factors = torch.load(output_dir / "layer_0" / "palu_factors.pt", weights_only=True)
    assert set(factors) == {"k_down", "k_up", "v_down", "v_up", "o_weight"}
    assert torch.equal(factors["k_down"], tensors[f"{prefix}.k_proj.down.weight"])
    assert json.loads((output_dir / "layer_0" / "meta.json").read_text()) == {
        "layer": 0,
        "ranks": ranks,
    }
    assert json.loads((output_dir / "palu_config.json").read_text())["actual_ratio"] == 0.5
