"""CPU checks for Phi rank allocation and saved attention replay."""

import torch
from transformers import Phi3Config, Phi3ForCausalLM

from aftermath_kv.models.modeling_phi3_compressed import attention_states
from aftermath_kv.research.phi_equivalence import build_identity_attention, build_saved_attention
from aftermath_kv.research.phi_rank_audit import rank_profile


def test_rank_profile_exposes_minimum_group_ratio():
    payload = {
        "head_group_size": 2,
        "layers": [{"k": [8, 16], "v": [16, 16]}],
    }
    rows = rank_profile(payload, head_dim=8)
    assert rows[0]["minimum_group_ratio"] == 0.5
    assert rows[1]["mean_group_ratio"] == 1.0


def test_saved_phi_attention_matches_pre_export_before_and_after_fusion():
    config = Phi3Config(
        vocab_size=64, hidden_size=64, intermediate_size=128, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=128,
        bos_token_id=1, eos_token_id=2, pad_token_id=0,
    )
    config._attn_implementation = "eager"
    torch.manual_seed(12)
    model = Phi3ForCausalLM(config).eval()
    source = model.model.layers[0].self_attn
    ranks = {"k": [32], "v": [32]}
    target = build_identity_attention(source, config, 0, ranks)
    model.model.layers[0].self_attn = target
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.inference_mode():
        pre_export = model(ids, use_cache=False).logits
    state = attention_states(model)[0]
    for fused in (False, True):
        restored = build_saved_attention(source, config, 0, ranks, state)
        if fused:
            restored.fuse_compact_projection()
        model.model.layers[0].self_attn = restored
        with torch.inference_mode():
            actual = model(ids, use_cache=False).logits
        torch.testing.assert_close(actual, pre_export, rtol=3e-5, atol=3e-5)
