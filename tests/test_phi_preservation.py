"""Small CPU controls for the Phi recovery study; no downloads."""

import copy

import pytest
import torch
from transformers import Phi3Config
from transformers.models.phi3.modeling_phi3 import Phi3DecoderLayer

from aftermath_kv.models.modeling_phi3_compressed import Phi3Float32RotaryEmbedding
from aftermath_kv.research.common import development_gate
from aftermath_kv.research.phi_hparam_screen import _attention, _forward
from aftermath_kv.research.phi_preservation import (
    constrain_values,
    distribution_metrics,
    fold_values,
    propagate,
    topk_reference,
)
from aftermath_kv.training.palu import refine_layer


def fixture():
    torch.manual_seed(7)
    config = Phi3Config(
        hidden_size=32, intermediate_size=64, num_hidden_layers=1,
        num_attention_heads=4, num_key_value_heads=2,
        max_position_embeddings=128, original_max_position_embeddings=128,
        vocab_size=64, attention_dropout=0.0,
    )
    config._attn_implementation = "sdpa"
    source = Phi3DecoderLayer(config, 0).to(torch.bfloat16).eval().requires_grad_(False)
    target = copy.deepcopy(source)
    target.self_attn = _attention(source, config, 0, {"k": [4, 4], "v": [4, 4]},
                                  torch.eye(32), torch.device("cpu"))
    rotary = Phi3Float32RotaryEmbedding(config=config)
    inputs = torch.randn(3, 12, 32).to(torch.bfloat16)
    with torch.no_grad():
        reference = _forward(source.float(), inputs.float(), rotary)
    return target.float(), rotary, {"train_inputs": inputs, "train_references": reference}


def test_grouped_value_constraint_folds_exactly_and_preserves_original_output():
    target, rotary, data = fixture()
    # The fixture's compressed attention already has a folded W_O. Construct a
    # native-width frozen W_O for this independent algebra/gradient control.
    native = torch.nn.Linear(32, 32, bias=False)
    constrain_values(target.self_attn, native)
    target.float()
    frozen_output = target.self_attn.unfolded_value_output.original.weight.detach().clone()
    frozen_query = target.self_attn.q_proj.weight.detach().clone()
    initial_value_up = target.self_attn.v_proj.up.detach().clone()
    row = refine_layer(
        target, data["train_inputs"], data["train_references"], None, None,
        device=torch.device("cpu"), layer_index=0, seed=1, steps=2,
        learning_rate=1e-5, batch_size=2, weight_decay=0, gradient_clip=1,
        train_value_factors=True, anchor_strength=0.01,
    )
    assert row["trainable_parameters"] > 0
    assert row["gradient_norm"] > 0
    assert torch.equal(frozen_output, target.self_attn.unfolded_value_output.original.weight)
    assert torch.equal(frozen_query, target.self_attn.q_proj.weight)
    if row["accepted"]:
        assert not torch.equal(initial_value_up, target.self_attn.v_proj.up)
    with torch.no_grad():
        unfolded = _forward(target, data["train_inputs"].float(), rotary)
        fold_values(target.self_attn)
        folded = _forward(target, data["train_inputs"].float(), rotary)
    torch.testing.assert_close(folded, unfolded, atol=1e-6, rtol=1e-5)
    assert not any("unfolded" in key for key in target.self_attn.state_dict())


def test_propagation_matches_bfloat16_deployed_layer_and_does_not_modify_inputs():
    target, rotary, data = fixture()
    inputs = data["train_inputs"].clone()
    untouched = inputs.clone()
    expected_layer = copy.deepcopy(target).to(torch.bfloat16)
    with torch.no_grad():
        expected = _forward(expected_layer, inputs, rotary)
    actual = propagate(target, inputs, rotary, torch.device("cpu"), batch_size=2)
    assert actual.dtype == torch.bfloat16
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)
    assert torch.equal(inputs, untouched)


def test_phi_style_five_head_groups_fold_with_gqa():
    config = Phi3Config(
        hidden_size=160, intermediate_size=256, num_hidden_layers=1,
        num_attention_heads=20, num_key_value_heads=10,
        max_position_embeddings=128, original_max_position_embeddings=128,
        vocab_size=64, attention_dropout=0.0,
    )
    config._attn_implementation = "sdpa"
    source = Phi3DecoderLayer(config, 0).to(torch.bfloat16).eval().requires_grad_(False)
    target = copy.deepcopy(source)
    target.self_attn = _attention(source, config, 0, {"k": [24, 24], "v": [24, 24]},
                                  torch.eye(160), torch.device("cpu"))
    constrain_values(target.self_attn, source.self_attn.o_proj)
    target.float()
    inputs = torch.randn(2, 7, 160)
    rotary = Phi3Float32RotaryEmbedding(config=config)
    with torch.no_grad():
        before = _forward(target, inputs, rotary)
        fold_values(target.self_attn)
        after = _forward(target, inputs, rotary)
    torch.testing.assert_close(before, after, atol=1e-6, rtol=1e-5)


def test_aggregated_tail_kl_is_a_lower_bound_and_zero_for_identity():
    torch.manual_seed(3)
    teacher = torch.randn(13, 101)
    student = teacher + torch.randn_like(teacher) * 0.2
    reference = topk_reference(teacher, 8)
    identical = distribution_metrics(teacher, reference)
    assert identical["kl_sum"] == pytest.approx(0, abs=1e-6)
    assert identical["top1_matches"] == 13
    measured = distribution_metrics(student, reference)["kl_sum"]
    full = (teacher.softmax(-1) * (teacher.log_softmax(-1) - student.log_softmax(-1))).sum().item()
    assert 0 < measured <= full + 1e-6


def test_development_gate_requires_both_groups_and_guards_nll():
    control = {"wiki_validation": {"kl": 0.1, "nll": 2.0},
               "instruction_continuations": {"kl": 0.2, "nll": 1.0}}
    candidate = copy.deepcopy(control)
    candidate["wiki_validation"]["kl"] = 0.09
    candidate["instruction_continuations"]["kl"] = 0.18
    assert development_gate(candidate, control) == pytest.approx((True, 0.9))
    candidate["wiki_validation"]["nll"] = 2.02
    assert not development_gate(candidate, control)[0]
    candidate["wiki_validation"]["nll"] = 2.0
    candidate["instruction_continuations"]["kl"] = 0.22
    assert not development_gate(candidate, control)[0]
