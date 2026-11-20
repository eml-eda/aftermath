from __future__ import annotations

import torch
from transformers import Qwen3Config
from transformers.cache_utils import DynamicCache

from aftermath_kv.models.modeling_qwen3_low_rank import Qwen3LowRankAttention


def test_qwen3_low_rank_attention_chunked_cache_matches_full_forward():
    torch.manual_seed(7)
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=48,
        intermediate_size=96,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        attention_bias=False,
        attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    attention = Qwen3LowRankAttention(
        rank_kq=16, rank_v=16, config=config, layer_idx=0
    ).eval()
    hidden = torch.randn(1, 8, config.hidden_size)

    def causal_mask(start: int, end: int) -> torch.Tensor:
        queries = torch.arange(start, end)[:, None]
        keys = torch.arange(end)[None, :]
        return (keys > queries).to(hidden.dtype)[None, None] * -1e4

    with torch.no_grad():
        full = attention(
            hidden,
            attention_mask=causal_mask(0, 8),
            position_ids=torch.arange(8)[None],
        )[0]
        cache = DynamicCache()
        attention(
            hidden[:, :4],
            attention_mask=causal_mask(0, 4),
            position_ids=torch.arange(4)[None],
            past_key_value=cache,
            use_cache=True,
        )
        chunked = attention(
            hidden[:, 4:],
            attention_mask=causal_mask(4, 8),
            position_ids=torch.arange(4, 8)[None],
            past_key_value=cache,
            use_cache=True,
        )[0]

    assert cache.get_seq_length() == 8
    assert cache.layers[0].keys.shape[-1] == 8
    torch.testing.assert_close(chunked, full[:, 4:], atol=2e-5, rtol=2e-5)
