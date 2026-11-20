import pytest
import torch

from aftermath_kv.decomposition.recalkv import (
    calibrated_low_rank_factors,
    cka_matrix,
    greedy_head_permutation,
    linear_cka,
    reorder_output_heads,
)


def _feature_cka(x, y):
    x = x.float() - x.float().mean(0, keepdim=True)
    y = y.float() - y.float().mean(0, keepdim=True)
    return (x.T @ y).square().sum() / (
        torch.linalg.vector_norm(x.T @ x) * torch.linalg.vector_norm(y.T @ y)
    ).clamp_min(1e-12)


@pytest.mark.parametrize("shape", [(4, 32), (16, 8), (128, 256)])
def test_gram_cka_matches_original_feature_formula(shape):
    torch.manual_seed(12)
    x, y = torch.randn(shape), torch.randn(shape)
    torch.testing.assert_close(linear_cka(x, y), _feature_cka(x, y), rtol=2e-6, atol=2e-7)


def test_head_cka_matches_old_scores_and_grouping_without_autograd():
    torch.manual_seed(4)
    weight = torch.randn(64, 128, requires_grad=True)
    heads = weight.detach().reshape(8, 8, 128)
    expected = torch.eye(8)
    for i in range(8):
        for j in range(i + 1, 8):
            expected[i, j] = expected[j, i] = _feature_cka(heads[i], heads[j])
    saved = []
    with torch.autograd.graph.saved_tensors_hooks(lambda t: (saved.append(t) or t), lambda t: t):
        actual = cka_matrix(weight, 8)
    assert not saved
    assert not actual.requires_grad
    torch.testing.assert_close(actual, expected, rtol=2e-6, atol=2e-7)
    assert greedy_head_permutation(actual, 4) == greedy_head_permutation(expected, 4)


def test_head_cka_uses_head_sized_not_input_sized_grams():
    # Llama-2 geometry, including requires_grad=True as in the failing build.
    weight = torch.randn(4096, 4096, requires_grad=True)
    result = cka_matrix(weight, 32)
    assert result.shape == (32, 32)
    assert torch.isfinite(result).all()
    assert not result.requires_grad


def test_recalkv_build_disables_gradients(monkeypatch):
    import aftermath_kv.commands.recalkv_pipeline as recalkv_pipeline

    def stop_at_config(*args, **kwargs):
        assert not torch.is_grad_enabled()
        raise RuntimeError("checked no-grad boundary")

    monkeypatch.setattr(recalkv_pipeline.AutoConfig, "from_pretrained", stop_at_config)
    from types import SimpleNamespace
    with pytest.raises(RuntimeError, match="checked no-grad boundary"):
        recalkv_pipeline.build(SimpleNamespace(model="tiny", cache_dir=None, revision="pinned"))


def test_tiny_mha_recalkv_build_exports_reloads_and_decodes(tmp_path, monkeypatch):
    import json
    from types import SimpleNamespace

    from transformers import LlamaConfig, LlamaForCausalLM

    import aftermath_kv.commands.recalkv_pipeline as recalkv_pipeline
    from aftermath_kv.campaign.short_benchmarks import _model_weights
    from aftermath_kv.models.modeling_llama_palu import LlamaPaluForCausalLM

    config = LlamaConfig(vocab_size=64, hidden_size=64, intermediate_size=128,
                         num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=4,
                         head_dim=16, attention_bias=False)
    source = tmp_path / "source"
    LlamaForCausalLM(config).save_pretrained(source)
    state = tmp_path / "state"
    (state / "covariance").mkdir(parents=True)
    for index in range(2):
        torch.save(torch.eye(64), state / "covariance" / f"layer_{index}.pt")
    rank_file = tmp_path / "ranks.json"
    rank_file.write_text(json.dumps({"schema_version": 1, "method": "palu",
                                    "actual_ratio": 0.75, "head_group_size": 2,
                                    "layers": [{"k": [24, 24], "v": [24, 24]} for _ in range(2)]}))
    monkeypatch.setattr(recalkv_pipeline.AutoTokenizer, "from_pretrained",
                        lambda *a, **kw: SimpleNamespace(save_pretrained=lambda path: None))
    output = tmp_path / "output"
    recalkv_pipeline.build(SimpleNamespace(model=str(source), cache_dir=None, revision=None,
                                           palu_config=rank_file, state_dir=state, save_dir=output,
                                           num_iter=1, ovc_ridge=1e-5, head_group_size=2))
    assert _model_weights(output)
    payload = json.loads((output / "recalkv_config.json").read_text())
    assert len(payload["layers"]) == 2
    assert all(layer["v"] == [48] for layer in payload["layers"])
    model = LlamaPaluForCausalLM.from_pretrained(output, palu_config=payload).eval()
    with torch.no_grad():
        prefill = model(torch.tensor([[1, 2, 3]]), use_cache=True)
        decoded = model(torch.tensor([[4]]), past_key_values=prefill.past_key_values, use_cache=True)
    assert decoded.logits.shape == (1, 1, 64)
    assert torch.isfinite(decoded.logits).all()


def test_cka_and_head_permutation_are_deterministic() -> None:
    first = torch.eye(4)
    second = first + 0.01
    third = torch.flip(first, dims=(0,))
    fourth = third + 0.01
    weight = torch.cat((first, second, third, fourth), dim=0)
    similarity = cka_matrix(weight, num_heads=4)
    permutation = greedy_head_permutation(similarity, group_size=2)
    assert torch.allclose(similarity, similarity.T)
    assert torch.allclose(similarity.diagonal(), torch.ones(4))
    assert sorted(permutation.order) == list(range(4))
    assert tuple(permutation.order[index] for index in permutation.inverse) == tuple(range(4))


def test_reorder_output_heads() -> None:
    weight = torch.arange(24).reshape(6, 4)
    reordered = reorder_output_heads(weight, (2, 0, 1))
    expected = weight.view(3, 2, 4)[[2, 0, 1]].reshape_as(weight)
    assert torch.equal(reordered, expected)


def test_offline_calibration_improves_low_rank_reconstruction() -> None:
    generator = torch.Generator().manual_seed(4)
    inputs = torch.randn(64, 6, generator=generator)
    true_left = torch.randn(5, 2, generator=generator)
    true_right = torch.randn(2, 6, generator=generator)
    outputs = inputs @ true_right.T @ true_left.T
    left, right = calibrated_low_rank_factors(inputs, outputs, rank=2)
    reconstruction = inputs @ right.T @ left.T
    assert torch.mean((outputs - reconstruction) ** 2) < 1e-8
    assert left.shape == (5, 2)
    assert right.shape == (2, 6)
