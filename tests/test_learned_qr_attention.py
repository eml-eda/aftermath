from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen3Config, Qwen3ForCausalLM
from transformers.models.llama.modeling_llama import LlamaRotaryEmbedding
from transformers.models.qwen3.modeling_qwen3 import Qwen3RotaryEmbedding

from aftermath_kv.decomposition.factors import FactorPair
from aftermath_kv.models.decompose_modules import (
    LlamaLearnedQRAttnDecoderLayer,
    Qwen3LearnedQRAttnDecoderLayer,
)


def _hidden(output):
    return output if torch.is_tensor(output) else output[0]


@pytest.mark.parametrize("family", ("llama", "qwen3"))
def test_full_rank_learned_qr_decoder_matches_original_for_gqa(family):
    torch.manual_seed(23)
    if family == "qwen3":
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
        model = Qwen3ForCausalLM(config)
        decoder_class = Qwen3LearnedQRAttnDecoderLayer
        rotary_class = Qwen3RotaryEmbedding
        head_dim = 16
    else:
        config = LlamaConfig(
            vocab_size=64,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=1,
            num_attention_heads=4,
            num_key_value_heads=2,
            attention_bias=False,
            attention_dropout=0.0,
        )
        model = LlamaForCausalLM(config)
        decoder_class = LlamaLearnedQRAttnDecoderLayer
        rotary_class = LlamaRotaryEmbedding
        head_dim = 8
    config._attn_implementation = "eager"
    original = model.model.layers[0].eval()
    full_rank = config.num_key_value_heads * head_dim
    shared_identity = FactorPair(torch.eye(head_dim), torch.eye(head_dim), "identity")
    per_head_identity = FactorPair(
        torch.eye(head_dim).repeat(config.num_key_value_heads, 1, 1),
        torch.eye(head_dim).repeat(config.num_key_value_heads, 1, 1),
        "identity",
    )
    compressed = decoder_class(
        original,
        SimpleNamespace(),
        shared_identity,
        full_rank,
        per_head_identity,
        full_rank,
        config,
        0,
    ).eval()
    hidden_states = torch.randn(2, 7, config.hidden_size)
    position_ids = torch.arange(hidden_states.shape[1]).unsqueeze(0).expand(2, -1)
    position_embeddings = rotary_class(config=config)(hidden_states, position_ids)

    with torch.no_grad():
        reference = _hidden(
            original(
                hidden_states,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
        )
        prediction = _hidden(
            compressed(
                hidden_states,
                position_ids=position_ids,
                position_embeddings=position_embeddings,
            )
        )

    torch.testing.assert_close(prediction, reference, atol=2e-5, rtol=2e-5)


def test_qwen_nonorthogonal_parameters_survive_fp16_forward():
    torch.manual_seed(31)
    config = Qwen3Config(
        vocab_size=64, hidden_size=48, intermediate_size=96, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        attention_bias=False, attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    original = Qwen3ForCausalLM(config).model.layers[0].half().eval()
    encoder = torch.nn.Parameter(torch.eye(16, dtype=torch.float32))
    decoder = torch.nn.Parameter(torch.eye(16, dtype=torch.float32))
    value_encoder = torch.nn.Parameter(torch.eye(16, dtype=torch.float32).repeat(2, 1, 1))
    value_decoder = torch.nn.Parameter(torch.eye(16, dtype=torch.float32).repeat(2, 1, 1))
    compressed = Qwen3LearnedQRAttnDecoderLayer(
        original, SimpleNamespace(), FactorPair(encoder, decoder, "untied"), 32,
        FactorPair(value_encoder, value_decoder, "untied"), 32, config, 0,
    ).half()
    hidden_states = torch.randn(1, 4, config.hidden_size, dtype=torch.float16)
    position_ids = torch.arange(4).unsqueeze(0)
    position_embeddings = Qwen3RotaryEmbedding(config=config)(hidden_states, position_ids)

    output = _hidden(compressed(
        hidden_states, position_ids=position_ids, position_embeddings=position_embeddings,
    ))
    output.float().sum().backward()

    assert compressed.self_attn.K_encoder is encoder
    assert compressed.self_attn.K_decoder is decoder
    assert encoder.dtype == torch.float32
    assert decoder.dtype == torch.float32
    assert encoder.grad is not None
    assert decoder.grad is not None
