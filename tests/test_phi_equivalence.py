import copy

import torch
from transformers import Phi3Config, Phi3ForCausalLM

from aftermath_kv.research.phi_equivalence import build_identity_attention


def test_grouped_identity_phi_attention_matches_native() -> None:
    config = Phi3Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(17)
    original = Phi3ForCausalLM(config).eval()
    compressed = copy.deepcopy(original)
    source = compressed.model.layers[0].self_attn
    compressed.model.layers[0].self_attn = build_identity_attention(
        source,
        config,
        0,
        {"k": [16, 16], "v": [16, 16]},
    )
    inputs = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(
        compressed(inputs, use_cache=False).logits,
        original(inputs, use_cache=False).logits,
        atol=3e-5,
        rtol=3e-5,
    )
