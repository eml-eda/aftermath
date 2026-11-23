"""CPU controls for the matched attention-versus-decoder objective experiment."""

import copy
import json

import pytest
import torch
from transformers import Qwen3Config
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

from aftermath_kv.models.modeling_qwen3_palu import Qwen3PaluDecoderLayer
from aftermath_kv.research.decoder_objective_ablation import (
    order_for_layer,
    parameter_signature,
    tensor_hash,
    verify_parent,
    verify_reproduction,
)
from aftermath_kv.training.learned_qr import _build_layer_kwargs, _forward_with_attention
from aftermath_kv.training.losses import reconstruction_loss
from aftermath_kv.training.palu import palu_trainable_parameters, refine_layer


def fixture():
    torch.manual_seed(3)
    config = Qwen3Config(hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    config._attn_implementation = "sdpa"
    source = Qwen3DecoderLayer(config, 0).eval().requires_grad_(False)
    target = Qwen3PaluDecoderLayer({"k": [4, 4], "v": [4, 4]}, config, 0).eval()
    inputs = torch.randn(3, 7, 32)
    positions = torch.arange(7)[None]
    kwargs = _build_layer_kwargs(source, inputs, None, positions, 0, "qwen", config)
    with torch.no_grad():
        references, attention = _forward_with_attention(source, inputs, kwargs)
    return target, inputs, positions, references, attention


@pytest.mark.parametrize("arm", ["attention", "decoder"])
def test_target_gradient_budget_frozen_parameters_and_common_gate(arm, monkeypatch):
    target, inputs, positions, references, attention = fixture()
    selected = {id(p) for p in palu_trainable_parameters(target)}
    frozen = {name: p.detach().clone() for name, p in target.named_parameters() if id(p) not in selected}
    initial = [p.detach().clone() for p in palu_trainable_parameters(target)]
    candidate = []
    # Force rejection independently of the optimization target. Candidate must
    # be captured before rollback, with exactly the same decoder-based gate.
    calls = []
    def gate(*args, **kwargs):
        calls.append(args[2])
        return float(len(calls))
    monkeypatch.setattr("aftermath_kv.training.palu._mean_layer_loss", gate)
    result = refine_layer(target, inputs, references, None, positions, device="cpu", layer_index=0,
        seed=1, steps=2, learning_rate=3e-4, batch_size=1, weight_decay=0., gradient_clip=1.,
        training_target=arm, attention_references=attention if arm == "attention" else None,
        candidate_callback=lambda layer: candidate.extend(p.detach().clone() for p in palu_trainable_parameters(layer)),
        batch_order=[2, 0])
    assert result["training_target"] == arm
    assert result["gradient_norm"] > 0
    assert not result["accepted"]
    assert all(value is references for value in calls)
    assert [step["indices"] for step in result["step_metrics"]] == [[2], [0]]
    assert any(not torch.equal(a, b) for a, b in zip(initial, candidate, strict=True))
    for a, p in zip(initial, palu_trainable_parameters(target), strict=True):
        assert torch.equal(a, p)
    for name, p in target.named_parameters():
        if name in frozen:
            assert torch.equal(frozen[name], p)
            assert not p.requires_grad
    assert not target.self_attn._forward_hooks


def test_normalization_is_exact_requested_formula():
    x, y = torch.randn(2, 3, 8), torch.randn(2, 3, 8)
    expected = ((torch.nn.functional.layer_norm(x, (8,), eps=1e-5)
                - torch.nn.functional.layer_norm(y, (8,), eps=1e-5)) ** 2).mean()
    torch.testing.assert_close(reconstruction_loss(x, y, "layer_normalized"), expected, atol=0, rtol=0)


def test_identical_starting_parameters_and_exact_schedule():
    target, *_ = fixture()
    assert parameter_signature(target) == parameter_signature(copy.deepcopy(target))
    for layer in range(36):
        order = order_for_layer(layer)
        assert len(order) == len(set(order)) == 50
        assert min(order) >= 0 and max(order) < 256
        assert order == order_for_layer(layer)
    assert order_for_layer(0) != order_for_layer(1)
    assert tensor_hash(torch.arange(8)) == tensor_hash(torch.arange(8).clone())


def test_reproduction_gate_and_parent_hash_rejection(tmp_path):
    keys = ("attention_relative_frobenius", "decoder_relative_frobenius", "decoder_cosine")
    verify_reproduction({"means": dict(zip(keys, (.507521, .042155, .996044), strict=True))}, "palu")
    with pytest.raises(ValueError, match="Reproduction"):
        verify_reproduction({"means": dict.fromkeys(keys, 0.)}, "palu")
    (tmp_path / "artifact.json").write_text(json.dumps({}))
    with pytest.raises(ValueError, match="hash mismatch"):
        verify_parent(tmp_path, {"sha256": {"artifact.json": "wrong"}})


def test_invalid_target_is_rejected():
    target, inputs, positions, references, _ = fixture()
    with pytest.raises(ValueError, match="attention references"):
        refine_layer(target, inputs, references, None, positions, device="cpu", layer_index=0,
            seed=1, steps=2, learning_rate=3e-4, batch_size=1, weight_decay=0., gradient_clip=1.,
            training_target="attention")


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA smoke test")
@pytest.mark.parametrize("arm", ["attention", "decoder"])
def test_cuda_fp32_sdpa_training_smoke(arm):
    target, inputs, positions, references, attention = fixture()
    target.cuda()
    result = refine_layer(target, inputs, references, None, positions, device="cuda:0", layer_index=0,
        seed=1, steps=2, learning_rate=3e-4, batch_size=1, weight_decay=0., gradient_clip=1.,
        training_target=arm, attention_references=attention if arm == "attention" else None,
        batch_order=[2, 0])
    assert result["optimizer_peak_gpu_gib"] > 0
    assert result["gradient_norm"] > 0
    assert all(torch.isfinite(p).all() for p in palu_trainable_parameters(target))
    assert not target.self_attn._forward_hooks


def test_fixed_ppl_inputs_reuse_without_resampling(tmp_path, monkeypatch):
    from types import SimpleNamespace

    from aftermath_kv.evaluation.evaluate import evaluate_ppl

    class Tiny(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(use_cache=True)
            self.model = lambda x: (torch.nn.functional.one_hot(x, num_classes=8).float(),)
            self.lm_head = torch.nn.Identity()
    tokens = {"wikitext2": torch.arange(8)[None], "c4": torch.arange(8)[None]}
    path = tmp_path / "ppl.pt"
    torch.save(tokens, path)
    monkeypatch.setattr("aftermath_kv.evaluation.evaluate.get_eval_loaders", lambda *a, **kw: pytest.fail("Resampled inputs"))
    result = evaluate_ppl(Tiny(), None, "wikitext2,c4", "cpu", seqlen=4, fixed_inputs_path=path)
    assert result["wikitext2"] == result["c4"]
    assert result["c4"] > 1
