"""CPU regression for identical-input cache isolation."""

import torch
from transformers import Qwen3Config

from aftermath_kv.models.modeling_qwen3_palu import Qwen3PaluAttention
from aftermath_kv.research.inference_layer_diagnostic import isolated_attention


def test_identical_input_fp32_cache_isolation():
    torch.manual_seed(17)
    config = Qwen3Config(
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=64,
    )
    config._attn_implementation = "sdpa"
    module = Qwen3PaluAttention({"k": [16], "v": [24]}, config, 0).eval()
    hidden = torch.randn(1, 17, 32)
    full, cached = isolated_attention(module, hidden, config)
    assert full.shape == cached.shape == (1, 32)
    torch.testing.assert_close(full, cached, atol=1e-6, rtol=1e-5)
