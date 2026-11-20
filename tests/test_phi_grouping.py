"""Head grouping, restricted scopes and checkpointed block/KL controls."""

import copy

import pytest
import torch
from transformers import Phi3Config, Phi3ForCausalLM
from transformers.models.phi3.modeling_phi3 import Phi3DecoderLayer

from aftermath_kv.models.modeling_phi3_compressed import Phi3Float32RotaryEmbedding
from aftermath_kv.research.phi_block_refine import block_forward, logit_kl, refine_block
from aftermath_kv.research.phi_grouping import development_prompts, grouping_profile
from aftermath_kv.research.phi_hparam_screen import _attention, _forward
from aftermath_kv.training.palu import refine_layer


@pytest.mark.parametrize("group_size", [1, 2, 5])
def test_profiles_match_budget_and_preserve_fisher_costs_closely(group_size):
    source = {"layers": [{"k": [184, 184], "v": [640, 640]}]
              + [{"k": [448, 448], "v": [448, 448]} for _ in range(39)],
              "rank_block_size": 8, "head_group_size": 5}
    # Make the budget divisible by all three possible numbers of groups.
    source["layers"][1]["k"] = [480, 480]
    untouched = copy.deepcopy(source)
    result = grouping_profile(source, group_size)
    def cost(payload):
        return sum(sum(layer[kind]) for layer in payload["layers"] for kind in ("k", "v"))
    assert cost(result) == cost(source)
    assert source == untouched
    assert len(result["layers"][0]["k"]) == 10 // group_size
    assert result["grouping_audit"]["maximum_pathway_channel_rounding"] <= 10 // group_size
    if group_size == 5:
        assert result["layers"] == source["layers"]


def tiny_layers(count=2):
    torch.manual_seed(12)
    config = Phi3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=count,
                        num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
                        max_position_embeddings=128, original_max_position_embeddings=128,
                        attention_dropout=0)
    config._attn_implementation = "sdpa"
    source = torch.nn.ModuleList([Phi3DecoderLayer(config, i).to(torch.bfloat16).eval().requires_grad_(False)
                                  for i in range(count)])
    target = copy.deepcopy(source)
    for i, layer in enumerate(target):
        layer.self_attn = _attention(source[i], config, i, {"k": [4, 4], "v": [4, 4]},
                                     torch.eye(32), torch.device("cpu"))
    rotary = Phi3Float32RotaryEmbedding(config=config)
    inputs = torch.randn(3, 9, 32)
    with torch.no_grad():
        references = block_forward(source.float(), inputs, rotary)
    return target.float(), inputs, references, rotary


@pytest.mark.parametrize("scope", ["key", "encoders"])
def test_restricted_scopes_preserve_folded_output(scope):
    layers, inputs, references, rotary = tiny_layers(1)
    target = layers[0]
    output = target.self_attn.o_proj.weight.detach().clone()
    row = refine_layer(target, inputs, references, None, None, device=torch.device("cpu"),
                       layer_index=0, seed=1, steps=2, learning_rate=1e-5, batch_size=2,
                       weight_decay=0, gradient_clip=1, train_scope=scope)
    assert row["gradient_norm"] > 0
    assert torch.equal(output, target.self_attn.o_proj.weight)
    assert not target.self_attn.q_proj.weight.requires_grad
    assert not target.self_attn.o_proj.weight.requires_grad


def test_logit_kl_identity_and_gradient_through_frozen_head():
    norm = torch.nn.LayerNorm(32).requires_grad_(False)
    head = torch.nn.Linear(32, 67, bias=False).requires_grad_(False)
    reference = torch.randn(2, 9, 32)
    prediction = (reference + torch.randn_like(reference) * 0.1).requires_grad_(True)
    value = logit_kl(prediction, reference, norm, head, chunk_size=4)
    assert value > 0
    value.backward()
    assert torch.isfinite(prediction.grad).all()
    assert head.weight.grad is None
    assert logit_kl(reference, reference, norm, head, chunk_size=4).abs() < 1e-6


def test_checkpointed_block_update_is_finite_and_keeps_q_frozen():
    layers, inputs, references, rotary = tiny_layers()
    query = layers[0].self_attn.q_proj.weight.detach().clone()
    norm = torch.nn.LayerNorm(32).requires_grad_(False)
    head = torch.nn.Linear(32, 64, bias=False).requires_grad_(False)
    row = refine_block(layers, inputs, references, rotary, device=torch.device("cpu"), seed=1,
                       steps=2, effective_batch=2, kl_weight=0.1, norm=norm, head=head)
    assert row["gradient_norm"] > 0
    assert row["parameter_delta_norm"] > 0
    assert torch.equal(query, layers[0].self_attn.q_proj.weight)
    with torch.no_grad():
        direct = block_forward(layers, inputs, rotary)
        sequential = _forward(layers[1], _forward(layers[0], inputs, rotary), rotary)
    torch.testing.assert_close(direct, sequential)


def test_expanded_development_covers_eight_topics_without_training_labels():
    prompts = development_prompts()
    assert len(prompts) == 128
    assert len({row["group"] for row in prompts}) == 8
    assert len({row["prompt"] for row in prompts}) == 128
    assert all(set(row) == {"group", "prompt"} for row in prompts)


@pytest.mark.parametrize("group_size", [1, 2, 5])
def test_odd_rank_gqa_cache_and_compact_fusion(group_size):
    config = Phi3Config(hidden_size=320, intermediate_size=512, num_hidden_layers=1,
                        num_attention_heads=40, num_key_value_heads=10, vocab_size=64,
                        max_position_embeddings=128, original_max_position_embeddings=128,
                        bos_token_id=1, eos_token_id=2, pad_token_id=0, attention_dropout=0)
    config._attn_implementation = "sdpa"
    model = Phi3ForCausalLM(config).to(torch.bfloat16).eval()
    groups, rank = 10 // group_size, group_size * 8 - 3
    source = model.model.layers[0]
    source.self_attn = _attention(source, config, 0, {"k": [rank]*groups, "v": [rank]*groups},
                                  torch.eye(320), torch.device("cpu"))
    model.float()
    ids = torch.tensor([[1, 3, 5, 7]])
    with torch.no_grad():
        expected = model(ids, use_cache=False).logits
        prefix = model(ids[:, :3], use_cache=True)
        decoded = model(ids[:, 3:], past_key_values=prefix.past_key_values, use_cache=True).logits
        model.model.layers[0].self_attn.fuse_compact_projection()
        fused = model(ids, use_cache=False).logits
    torch.testing.assert_close(decoded[:, -1], expected[:, -1], atol=1e-5, rtol=1e-5)
    torch.testing.assert_close(fused, expected, atol=1e-5, rtol=1e-5)
    assert prefix.past_key_values.layers[0].keys.shape == (1, groups, 4, rank)
    assert prefix.past_key_values.layers[0].values.shape == (1, groups, 4, rank)
