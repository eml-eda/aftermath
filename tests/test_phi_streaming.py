"""Streaming Fisher is the same CE gradient, and dispatch follows replacement."""

import copy
import json

import torch
from transformers import Phi3Config, Phi3ForCausalLM

from aftermath_kv.artifacts import write_artifact_manifest
from aftermath_kv.models.modeling_phi3_compressed import (
    Phi3Float32RotaryEmbedding,
    attention_states,
)
from aftermath_kv.research.phi_hparam_screen import _attention, _forward
from aftermath_kv.research.phi_streaming import streaming_sample
from aftermath_kv.runtime.loading import load_palu_model
from aftermath_kv.training.palu import refine_layer


def tiny_model():
    torch.manual_seed(123)
    config = Phi3Config(
        hidden_size=32, intermediate_size=64, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, vocab_size=64,
        max_position_embeddings=128, original_max_position_embeddings=128,
        attention_dropout=0.0,
        pad_token_id=0, bos_token_id=1, eos_token_id=2,
    )
    config._attn_implementation = "sdpa"
    return Phi3ForCausalLM(config).eval()


def test_layerwise_fisher_matches_full_model_ce_gradients():
    model = tiny_model().requires_grad_(False)
    reference = copy.deepcopy(model)
    for layer in reference.model.layers:
        layer.self_attn.qkv_proj.weight.requires_grad_(True)
    tokens = torch.tensor([[1, 4, 9, 13, 26, 30, 7, 11]])
    cov = [torch.zeros(32, 32) for _ in model.model.layers]
    squares = [{k: torch.zeros(16, 32) for k in ("k", "v")} for _ in model.model.layers]
    loss = reference(tokens, labels=tokens).loss
    loss.backward()
    actual = streaming_sample(model, tokens, cov, squares, torch.device("cpu"),
                              Phi3Float32RotaryEmbedding(config=model.config))
    assert abs(actual - float(loss.detach())) < 1e-6
    for index, layer in enumerate(reference.model.layers):
        grad = layer.self_attn.qkv_proj.weight.grad
        torch.testing.assert_close(squares[index]["k"], grad[32:48].square(), atol=1e-10, rtol=2e-4)
        torch.testing.assert_close(squares[index]["v"], grad[48:].square(), atol=1e-10, rtol=2e-4)
        assert cov[index].diagonal().sum() > 0
    assert all(parameter.grad is None for parameter in model.parameters())


def test_refine_layer_accepts_new_recipe_and_preserves_frozen_weights():
    source = tiny_model().to(torch.bfloat16).model.layers[0].requires_grad_(False)
    rotary = Phi3Float32RotaryEmbedding(config=source.self_attn.config)
    target = copy.deepcopy(source)
    target.self_attn = _attention(source, source.self_attn.config, 0,
                                 {"k": [4, 4], "v": [4, 4]}, torch.eye(32), torch.device("cpu"))
    target.float()
    inputs = torch.randn(4, 8, 32)
    with torch.no_grad():
        refs = _forward(source.float(), inputs, rotary)
    query = target.self_attn.q_proj.weight.detach().clone()
    result = refine_layer(
        target, inputs, refs, None, torch.arange(8)[None], device=torch.device("cpu"),
        layer_index=0, seed=1, steps=4, learning_rate=3e-5, batch_size=2,
        weight_decay=0, gradient_clip=0.1, loss_kind="relative", output_lr_scale=0.1,
    )
    assert result["loss_kind"] == "relative"
    assert result["output_lr_scale"] == 0.1
    assert result["parameter_delta_norm"] > 0
    assert torch.equal(query, target.self_attn.q_proj.weight)


def test_phi_loading_replaces_before_dispatch(tmp_path):
    model = tiny_model().to(torch.bfloat16).requires_grad_(False)
    base, artifact = tmp_path / "base", tmp_path / "palu"
    model.save_pretrained(base)
    artifact.mkdir()
    payload = {"method": "palu", "head_group_size": 1, "actual_ratio": 0.5,
               "layers": [{"k": [4, 4], "v": [4, 4]} for _ in model.model.layers]}
    for index, layer in enumerate(model.model.layers):
        layer.self_attn = _attention(layer, model.config, index, payload["layers"][index],
                                    torch.eye(32), torch.device("cpu"))
    model.float()
    torch.save(attention_states(model), artifact / "phi3_attention_state.pt")
    write_artifact_manifest(artifact, artifact_type="compressed_model", method_id="palu",
                            model_id=str(base), model_revision=None, method_config=payload)
    (artifact / "palu_config.json").write_text(json.dumps(payload))
    loaded = load_palu_model(str(artifact), config=model.config, palu_config=payload,
                             device_map="auto", max_memory={"cpu": "4GiB"}, dtype=torch.float32)
    with torch.no_grad():
        tokens = torch.tensor([[1, 2, 3, 4]])
        torch.testing.assert_close(loaded(tokens).logits, model(tokens).logits, atol=3e-6, rtol=3e-5)
    assert hasattr(loaded, "hf_device_map")
    assert all(parameter.device.type == "cpu" for parameter in loaded.parameters())
