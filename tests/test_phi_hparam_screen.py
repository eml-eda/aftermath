"""Verify search isolation and ranking using tiny Phi fixtures, without downloads."""

import copy
import json
from dataclasses import replace

import pytest
import torch
from transformers import Phi3Config
from transformers.models.phi3.modeling_phi3 import Phi3DecoderLayer

from aftermath_kv.models.modeling_phi3_compressed import Phi3Float32RotaryEmbedding
from aftermath_kv.research.phi_hparam_screen import (
    Trial,
    _attention,
    _forward,
    aggregate,
    nonoverlapping_windows,
    parameter_groups,
    train_trial,
    winners,
)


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
    target.self_attn = _attention(
        source, config, 0, {"k": [4, 4], "v": [4, 4]}, torch.eye(32), torch.device("cpu"),
    )
    rotary = Phi3Float32RotaryEmbedding(config=config)
    inputs = torch.randn(5, 12, 32).to(torch.bfloat16)
    with torch.no_grad():
        bf16 = _forward(source, inputs, rotary)
        fp32 = _forward(source.float(), inputs.float(), rotary)
    return target.float(), rotary, {
        "train_inputs": inputs[:3], "train_references": fp32[:3],
        "validation_inputs": inputs[3:], "validation_references_fp32": fp32[3:],
        "validation_references_bf16": bf16[3:],
    }


def test_sampling_is_disjoint_and_seeded():
    first = nonoverlapping_windows(torch.arange(1000), 30, 16, 2)
    second = nonoverlapping_windows(torch.arange(1000), 30, 16, 2)
    assert torch.equal(first, second)
    assert first.unique().numel() == first.numel()
    # Initial calibration blocks and subsequent update blocks cannot overlap.
    assert not set(first[:10].flatten().tolist()) & set(first[10:].flatten().tolist())
    with pytest.raises(ValueError):
        nonoverlapping_windows(torch.arange(10), 2, 8, 2)


@pytest.mark.parametrize("scope,count", [("all", 4), ("key", 2), ("encoders", 2)])
def test_parameter_scope_freezes_q_norms_mlp_and_unused_value_up(scope, count):
    target, _, _ = fixture()
    groups = parameter_groups(target, Trial(scope=scope, output_lr_scale=0.1))
    assert sum(len(group["params"]) for group in groups) == count
    assert not target.self_attn.v_proj.up.requires_grad
    assert not target.self_attn.q_proj.weight.requires_grad
    assert not next(target.mlp.parameters()).requires_grad
    if scope == "all":
        assert groups[-1]["lr"] == pytest.approx(1e-6)
    else:
        assert not target.self_attn.o_proj.weight.requires_grad


def test_tiny_training_is_deterministic_finite_and_keeps_frozen_weights():
    target, rotary, data = fixture()
    frozen = target.self_attn.q_proj.weight.detach().clone()
    untouched = copy.deepcopy(target)
    trial = Trial(steps=2, batch_size=2)
    first = train_trial(target, data, trial, rotary, torch.device("cpu"))
    second = train_trial(untouched, data, trial, rotary, torch.device("cpu"))
    assert first["deployed_validation_loss_ratio"] == second["deployed_validation_loss_ratio"]
    assert first["max_gradient_norm"] > 0
    assert first["training_tokens"] == 48
    assert first["candidate_validation_bf16"]["loss"] > 0
    assert torch.equal(frozen, target.self_attn.q_proj.weight)
    assert target.self_attn.q_proj.weight.dtype == torch.float32
    assert any(not torch.equal(parameter, parameter.to(torch.bfloat16).float())
               for parameter in target.parameters() if parameter.requires_grad)


def test_failed_or_incomplete_candidates_cannot_win(tmp_path):
    good, bad, incomplete = Trial(), Trial(learning_rate=1e-4), Trial(steps=256)
    for trial, statuses in ((good, ["succeeded", "succeeded"]),
                            (bad, ["succeeded", "failed"]), (incomplete, ["succeeded"])):
        for layer, status in enumerate(statuses):
            path = tmp_path / "trials" / trial.id / f"layer_{layer}.json"
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"status": status, "deployed_validation_loss_ratio": 0.1}))
    assert winners([good, bad, incomplete], tmp_path, [0, 1]) == [good]
    assert aggregate([bad], tmp_path, [0, 1])[0]["mean_validation_loss_ratio"] is None
    assert good.id != replace(good, seed=3).id
