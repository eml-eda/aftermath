"""Check exact gradients, frozen native weights, disk Adam and resume."""

import copy

import pytest
import torch

from aftermath_kv.research.phi_joint_distill import (
    amp,
    disk_adam_step,
    final_kl_gradient,
    instruction_pairs,
    layer_parameters,
    restore,
    streamed_forward,
    streamed_reverse,
    training_order,
)


@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda", marks=pytest.mark.gpu)])
def test_streamed_phi_backward_matches_joint_autograd(device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    from transformers import Phi3Config
    from transformers.models.phi3.modeling_phi3 import Phi3DecoderLayer

    from aftermath_kv.models.modeling_phi3_compressed import Phi3Float32RotaryEmbedding
    from aftermath_kv.research.phi_hparam_screen import _attention, _forward

    config = Phi3Config(hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                        num_attention_heads=4, num_key_value_heads=2, vocab_size=71,
                        max_position_embeddings=128, original_max_position_embeddings=128,
                        attention_dropout=0)
    config._attn_implementation = "sdpa"
    layers = torch.nn.ModuleList([Phi3DecoderLayer(config, i).to(torch.bfloat16).eval() for i in range(2)])
    for i, layer in enumerate(layers):
        layer.self_attn = _attention(layer, config, i, {"k": [4, 4], "v": [4, 4]},
                                    torch.eye(32), torch.device("cpu"))
    layers.float()
    rotary = Phi3Float32RotaryEmbedding(config=config)
    inputs = torch.randn(1, 9, 32)

    for layer in layers:
        layer_parameters(layer)
    reference = copy.deepcopy(layers).to(device)
    norm = torch.nn.LayerNorm(32).requires_grad_(False)
    head = torch.nn.Linear(32, 71, bias=False).requires_grad_(False)
    hidden = inputs[:1]
    teacher = torch.randn_like(hidden)
    def forward(layer, h):
        return _forward(layer, h, rotary)
    norm.to(device)
    head.to(device)
    rotary.to(device)
    output = hidden.to(device)
    with amp(device):
        for layer in reference:
            output = forward(layer, output)
        target = head(norm(teacher.to(device))).float().log_softmax(-1)[:, 2:-1]
        prediction = head(norm(output)).float().log_softmax(-1)[:, 2:-1]
    expected = torch.nn.functional.kl_div(prediction, target, log_target=True,
                                         reduction="sum") / prediction.shape[1]
    expected.backward()
    streamed, cached = streamed_forward(layers, hidden, forward, device)
    loss, gradient = final_kl_gradient(streamed, teacher, norm, head, device=device, chunk=2, start=2)
    streamed_reverse(layers, cached, gradient, forward, device)
    torch.testing.assert_close(torch.tensor(loss), expected.detach().cpu(), atol=2e-6, rtol=2e-5)
    for (name, p), (_, q) in zip(layers.named_parameters(), reference.named_parameters(), strict=True):
        if p.requires_grad:
            assert p.grad is not None, name
            torch.testing.assert_close(p.grad, q.grad.cpu(), atol=3e-6 if device == "cpu" else 2e-3,
                                       rtol=3e-4 if device == "cpu" else .03)
        else:
            assert p.grad is None
    assert norm.weight.grad is None and head.weight.grad is None


def test_accumulation_disk_adam_and_resume_match_torch(tmp_path):
    torch.manual_seed(11)
    layers = torch.nn.ModuleList([torch.nn.Linear(3, 3), torch.nn.Linear(3, 2)])
    reference = copy.deepcopy(layers)
    optimizer = torch.optim.AdamW(reference.parameters(), lr=1e-4, weight_decay=0, foreach=False)
    for step in range(1, 4):
        for p, q in zip(layers.parameters(), reference.parameters(), strict=True):
            p.grad = torch.randn_like(p)
            q.grad = p.grad.clone()
        torch.nn.utils.clip_grad_norm_(list(reference.parameters()), 1.)
        optimizer.step()
        optimizer.zero_grad(set_to_none=True)
        disk_adam_step(layers, tmp_path, step, 1e-4)
        recovered = copy.deepcopy(layers)
        for p in recovered.parameters():
            p.data.zero_()
        assert restore(recovered, tmp_path) == step
        for p, q, r in zip(layers.parameters(), reference.parameters(), recovered.parameters(), strict=True):
            torch.testing.assert_close(p, q, atol=1e-7, rtol=1e-6)
            torch.testing.assert_close(p, r)
    # Simulate the atomic generation rename having preceded progress update.
    (tmp_path / "progress.json").unlink()
    assert restore(layers, tmp_path) == 3


def test_matched_order_and_training_prompts_are_separate():
    from aftermath_kv.research.phi_grouping import development_prompts

    records = [{"kind": "text"}] * 7 + [{"kind": "instruction"}] * 3
    order = training_order(records, 64, 4, 1)
    assert order == training_order(records, 64, 4, 1)
    assert order != training_order(records, 64, 4, 2)
    assert all([records[i]["kind"] for i in batch] == ["text"]*3+["instruction"] for batch in order)
    assert not ({prompt for prompt, _ in instruction_pairs()}
                & {row["prompt"] for row in development_prompts()})
