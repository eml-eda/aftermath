import json
from types import SimpleNamespace

import pytest
import torch
from transformers import Qwen3Config

from aftermath_kv.artifacts import load_rank_config
from aftermath_kv.commands.build_compressed_model import build_learned_qr_config_progressive_target
from aftermath_kv.methods.common import write_model_metadata
from aftermath_kv.runtime.loading import attention_head_dim, full_kv_rank


def test_qwen3_build_uses_explicit_head_dimension():
    config = Qwen3Config(
        hidden_size=5120,
        num_attention_heads=64,
        num_key_value_heads=8,
        head_dim=128,
    )

    assert config.hidden_size // config.num_attention_heads == 80
    assert attention_head_dim(config) == 128
    assert full_kv_rank(config) == 1024


def test_build_rejects_selection_saved_with_wrong_full_rank(tmp_path):
    ranks = [[512, 512] for _ in range(64)]
    torch.save(ranks, tmp_path / "progressive_config_target_0.8.pt")
    (tmp_path / "progressive_config_target_0.8.json").write_text(
        json.dumps({"rank_config": ranks, "actual_kv_ratio": 0.8})
    )
    logger = SimpleNamespace(info=lambda _message: None)

    with pytest.raises(ValueError, match="Rerun the LearnedQR select stage"):
        build_learned_qr_config_progressive_target(tmp_path, 0.8, 64, logger, full_rank=1024)


def test_learned_qr_metadata_uses_fresh_build_config_over_stale_manifest(tmp_path):
    stale_ranks = [[512, 512], [512, 512]]
    fresh_ranks = [[816, 712], [712, 712]]
    (tmp_path / "artifact.json").write_text(
        json.dumps({"method": "learned_qr", "rank_config": stale_ranks})
    )
    (tmp_path / "learned_qr_config.json").write_text(json.dumps(fresh_ranks))

    context = SimpleNamespace(
        method=SimpleNamespace(method_id="learned_qr"),
        config=SimpleNamespace(
            model=SimpleNamespace(model_id="Qwen/Qwen3-32B", revision="9216db5")
        ),
    )

    write_model_metadata(context, tmp_path)

    assert json.loads((tmp_path / "rank_config.json").read_text()) == fresh_ranks
    assert load_rank_config(tmp_path) == fresh_ranks
