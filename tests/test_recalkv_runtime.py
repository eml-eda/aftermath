import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from aftermath_kv.decomposition.palu import GroupedLowRankProjection, fuse_value_projection
from aftermath_kv.decomposition.recalkv import calibrated_factors_from_covariance
from aftermath_kv.models.modeling_llama_palu import LlamaPaluForCausalLM


def test_reordered_key_and_joint_value_full_rank_equivalence() -> None:
    torch.manual_seed(21)
    config = LlamaConfig(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        attention_bias=False,
    )
    config._attn_implementation = "eager"
    original = LlamaForCausalLM(config).eval()
    payload = {
        "schema_version": 1,
        "method": "recalkv",
        "actual_ratio": 1.0,
        "layers": [{"k": [16, 16], "v": [32], "k_head_order": [1, 0]}],
    }
    compressed = LlamaPaluForCausalLM(config, palu_config=payload).eval()
    target_state = compressed.state_dict()
    compressed.load_state_dict(
        {
            name: value
            for name, value in original.state_dict().items()
            if name in target_state and target_state[name].shape == value.shape
        },
        strict=False,
    )
    source = original.model.layers[0].self_attn
    target = compressed.model.layers[0].self_attn
    reordered = nn.Linear(64, 32, bias=False)
    reordered.weight.data.copy_(source.k_proj.weight.view(2, 16, 64)[[1, 0]].reshape(32, 64))
    target.k_proj = GroupedLowRankProjection.from_linear_whiten(
        reordered, [16, 16], torch.eye(64)
    )
    left, right = calibrated_factors_from_covariance(
        source.v_proj.weight, torch.eye(64), rank=32, iterations=1
    )
    target.v_proj = GroupedLowRankProjection(64, 32, [32], bias=False)
    target.v_proj.up.data[0].copy_(left)
    target.v_proj.down.weight.data.copy_(right)
    fuse_value_projection(target, source.o_proj, target.v_proj)

    input_ids = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(
        compressed(input_ids, use_cache=False).logits,
        original(input_ids, use_cache=False).logits,
        atol=8e-4,
        rtol=8e-4,
    )
