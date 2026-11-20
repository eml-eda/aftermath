from __future__ import annotations

import json
import weakref

import torch
from torch import nn
from transformers import LlamaConfig, LlamaForCausalLM

from aftermath_kv.decomposition.palu import GroupedLowRankProjection, fuse_value_projection
from aftermath_kv.runtime.loading import copy_compatible_model_weights, palu_model_for_export
from aftermath_kv.runtime.memory import log_host_memory
from aftermath_kv.training.palu import _capture_first_layer_inputs, finetune_decoder_outputs


class TrackedModel(nn.Module):
    def __init__(self, other_width: int):
        super().__init__()
        self.shared = nn.Linear(8, 8)
        self.changed = nn.Linear(8, other_width)
        self.state_views = []

    def state_dict(self, *args, **kwargs):
        result = super().state_dict(*args, **kwargs)
        self.state_views.extend(weakref.ref(value) for value in result.values())
        return result


def test_weight_copy_releases_all_state_views_before_dtype_moves():
    source, target = TrackedModel(4), TrackedModel(2)
    untouched = target.changed.weight.detach().clone()
    copy_compatible_model_weights(source, target)
    torch.testing.assert_close(source.shared.weight, target.shared.weight)
    torch.testing.assert_close(source.shared.bias, target.shared.bias)
    torch.testing.assert_close(target.changed.weight, untouched)
    assert source.state_views and target.state_views
    assert all(view() is None for view in source.state_views + target.state_views)


def _config():
    config = LlamaConfig(
        vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=3,
        num_attention_heads=4, num_key_value_heads=2, head_dim=8,
        attention_bias=False, attention_dropout=0.0,
    )
    config._attn_implementation = "eager"
    return config


def test_preallocated_input_capture_matches_embeddings_and_restores_model():
    model = LlamaForCausalLM(_config()).eval()
    loader = [(torch.tensor([[1, 2, 3, 4]]), None), (torch.tensor([[5, 6, 7, 8]]), None)]
    first_layer = model.model.layers[0]
    previous_cache = model.config.use_cache
    expected = model.model.embed_tokens(torch.cat([batch[0] for batch in loader])).detach()
    actual, _, positions = _capture_first_layer_inputs(
        model, loader, num_samples=2, device=torch.device("cpu")
    )
    torch.testing.assert_close(actual, expected)
    assert actual.is_contiguous() and not actual.requires_grad
    assert positions.shape == (1, 4)
    assert model.model.layers[0] is first_layer
    assert model.config.use_cache == previous_cache


def test_refinement_with_preallocated_references_preserves_shapes_and_finite_losses(tmp_path):
    torch.manual_seed(17)
    config = _config()
    original = LlamaForCausalLM(config).eval()
    payload = {
        "method": "palu", "head_group_size": 2,
        "layers": [{"k": [8], "v": [8]} for _ in range(3)],
    }
    compressed = palu_model_for_export(config, payload, torch.float32).eval()
    copy_compatible_model_weights(original, compressed)
    for source, target in zip(original.model.layers, compressed.model.layers, strict=True):
        covariance = torch.eye(config.hidden_size)
        for pathway in ("k", "v"):
            projection = GroupedLowRankProjection.from_linear_whiten(
                getattr(source.self_attn, pathway + "_proj"), [8], covariance
            )
            setattr(target.self_attn, pathway + "_proj", projection)
        fuse_value_projection(target.self_attn, source.self_attn.o_proj, target.self_attn.v_proj)
    loader = [(torch.tensor([[1, 2, 3, 4]]), None), (torch.tensor([[5, 6, 7, 8]]), None)]
    summary = finetune_decoder_outputs(
        original, compressed, loader, state_dir=tmp_path, target_ratio=0.5,
        num_samples=2, seed=1, device=torch.device("cpu"), steps=2, learning_rate=1e-5,
        start_layer=1, end_layer=3,
    )
    assert summary["num_layers"] == 2
    records = [json.loads(line) for line in (tmp_path / "finetune_0.5.jsonl").read_text().splitlines()]
    assert [row["layer"] for row in records] == [1, 2]
    assert all(row["final_loss"] <= row["initial_loss"] for row in records)
    assert all(torch.isfinite(parameter).all() for parameter in compressed.parameters())
    assert compressed(loader[0][0], use_cache=False).logits.shape == (1, 4, 64)


def test_host_memory_logging_is_readable_when_proc_is_unavailable(monkeypatch, capsys):
    monkeypatch.setattr("aftermath_kv.runtime.memory._proc_kib", lambda *args: None)
    log_host_memory("test", layer=3)
    line = capsys.readouterr().out
    record = json.loads(line.removeprefix("[host_memory] "))
    assert record["stage"] == "test" and record["layer"] == 3
    assert record["rss_gib"] is None and record["host_available_gib"] is None
    assert record["peak_rss_gib"] > 0
