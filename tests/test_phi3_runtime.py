import copy

import pytest
import torch
from transformers import Phi3Config, Phi3ForCausalLM
from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding

from aftermath_kv.decomposition.palu import GroupedLowRankProjection, fuse_value_projection
from aftermath_kv.models.attention_layout import materialize_qkv, projection_views
from aftermath_kv.models.modeling_phi3_compressed import (
    Phi3LowRankAttention,
    Phi3PaluAttention,
    attention_states,
    initialize_q_from_source,
)
from aftermath_kv.runtime.loading import load_low_rank_model, load_palu_model
from aftermath_kv.training.palu import _target_forward


def tiny_phi3_config() -> Phi3Config:
    config = Phi3Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        max_position_embeddings=128,
        bos_token_id=1,
        eos_token_id=2,
        pad_token_id=0,
    )
    config._attn_implementation = "eager"
    return config


def _install_low_rank(model: Phi3ForCausalLM, rank: int) -> None:
    head_dim = model.config.hidden_size // model.config.num_attention_heads
    for index, layer in enumerate(model.model.layers):
        source = layer.self_attn
        target = Phi3LowRankAttention(model.config, index, rank, rank)
        _, key, value = initialize_q_from_source(target, source)
        target.k_proj_low.load_state_dict(key.state_dict())
        target.v_proj_low.load_state_dict(value.state_dict())
        target.k_proj_up.weight.data.copy_(torch.eye(head_dim))
        target.o_proj_up.load_state_dict(source.o_proj.state_dict())
        layer.self_attn = target


def _install_palu(model: Phi3ForCausalLM, rank: int) -> None:
    for index, layer in enumerate(model.model.layers):
        source = layer.self_attn
        target = Phi3PaluAttention(model.config, index, {"k": [rank], "v": [rank]})
        _, key, value = initialize_q_from_source(target, source)
        covariance = torch.eye(model.config.hidden_size)
        target.k_proj = GroupedLowRankProjection.from_linear_whiten(key, [rank], covariance)
        target.v_proj = GroupedLowRankProjection.from_linear_whiten(value, [rank], covariance)
        fuse_value_projection(target, source.o_proj, target.v_proj)
        layer.self_attn = target


def test_phi3_low_rank_full_rank_forward_and_cache() -> None:
    torch.manual_seed(1)
    original = Phi3ForCausalLM(tiny_phi3_config()).eval()
    compressed = copy.deepcopy(original)
    _install_low_rank(compressed, rank=32)
    inputs = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(
        compressed(inputs, use_cache=False).logits,
        original(inputs, use_cache=False).logits,
        atol=2e-5,
        rtol=2e-5,
    )
    output = compressed(inputs, use_cache=True)
    assert output.past_key_values.layers[0].keys.shape == (1, 2, 4, 16)
    assert output.past_key_values.layers[0].values.shape == (1, 2, 4, 16)


def test_phi3_palu_full_rank_forward_and_cache() -> None:
    torch.manual_seed(2)
    original = Phi3ForCausalLM(tiny_phi3_config()).eval()
    compressed = copy.deepcopy(original)
    _install_palu(compressed, rank=32)
    inputs = torch.tensor([[1, 2, 3, 4]])
    torch.testing.assert_close(
        compressed(inputs, use_cache=False).logits,
        original(inputs, use_cache=False).logits,
        atol=3e-5,
        rtol=3e-5,
    )
    output = compressed(inputs, use_cache=True)
    assert output.past_key_values.layers[0].keys.shape == (1, 1, 4, 32)
    assert output.past_key_values.layers[0].values.shape == (1, 1, 4, 32)


def test_phi3_compressed_sdpa_is_causal_without_explicit_mask() -> None:
    config = tiny_phi3_config()
    config._attn_implementation = "sdpa"
    torch.manual_seed(41)
    original = Phi3ForCausalLM(config).eval()
    ids = torch.tensor([[1, 2, 3, 4, 5, 6, 7, 8]])
    changed_future = torch.tensor([[1, 2, 3, 4, 8, 7, 6, 5]])
    with torch.inference_mode():
        reference = original(ids, use_cache=False).logits
    for install in (_install_low_rank, _install_palu):
        compressed = copy.deepcopy(original)
        install(compressed, rank=32)
        seen_masks = []
        compressed.model.layers[0].self_attn.register_forward_pre_hook(
            lambda _module, _args, kwargs, masks=seen_masks: masks.append(
                kwargs.get("attention_mask")
            ),
            with_kwargs=True,
        )
        with torch.inference_mode():
            actual = compressed(ids, use_cache=False).logits
            changed = compressed(changed_future, use_cache=False).logits
        assert seen_masks and all(mask is None for mask in seen_masks)
        torch.testing.assert_close(actual, reference, rtol=3e-5, atol=3e-5)
        torch.testing.assert_close(changed[:, :4], actual[:, :4], rtol=3e-5, atol=3e-5)


def test_phi3_palu_sdpa_cached_decode_matches_native() -> None:
    config = tiny_phi3_config()
    config._attn_implementation = "sdpa"
    torch.manual_seed(42)
    original = Phi3ForCausalLM(config).eval()
    compressed = copy.deepcopy(original)
    _install_palu(compressed, rank=32)
    prefix = torch.tensor([[1, 2, 3, 4]])
    next_tokens = torch.tensor([[5, 6]])
    with torch.inference_mode():
        original_prefix = original(prefix, use_cache=True)
        compressed_prefix = compressed(prefix, use_cache=True)
        original_next = original(
            next_tokens, past_key_values=original_prefix.past_key_values, use_cache=True
        ).logits
        compressed_next = compressed(
            next_tokens, past_key_values=compressed_prefix.past_key_values, use_cache=True
        ).logits
    torch.testing.assert_close(compressed_next, original_next, rtol=3e-5, atol=3e-5)


def test_phi3_fused_compact_low_rank_projection_preserves_output() -> None:
    torch.manual_seed(17)
    model = Phi3ForCausalLM(tiny_phi3_config()).eval()
    _install_low_rank(model, rank=32)
    inputs = torch.tensor([[1, 2, 3, 4]])
    expected = model(inputs, use_cache=False).logits
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    for layer in model.model.layers:
        layer.self_attn.fuse_compact_projection()

    actual = model(inputs, use_cache=False).logits
    assert sum(parameter.numel() for parameter in model.parameters()) == parameter_count
    assert model.model.layers[0].self_attn.q_proj is None
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)


def test_phi3_fused_compact_palu_projection_preserves_output_and_cache() -> None:
    torch.manual_seed(19)
    model = Phi3ForCausalLM(tiny_phi3_config()).eval()
    _install_palu(model, rank=16)
    inputs = torch.tensor([[1, 2, 3, 4]])
    expected = model(inputs, use_cache=False).logits
    parameter_count = sum(parameter.numel() for parameter in model.parameters())

    for layer in model.model.layers:
        layer.self_attn.fuse_compact_projection()

    actual = model(inputs, use_cache=False).logits
    cached = model(inputs, use_cache=True)
    attention = model.model.layers[0].self_attn
    assert sum(parameter.numel() for parameter in model.parameters()) == parameter_count
    assert attention.q_proj is None
    assert attention.k_proj.down is None
    assert attention.v_proj.down is None
    assert cached.past_key_values.layers[0].keys.shape == (1, 1, 4, 16)
    assert cached.past_key_values.layers[0].values.shape == (1, 1, 4, 16)
    torch.testing.assert_close(actual, expected, atol=3e-5, rtol=3e-5)


def test_phi3_fused_projection_views_reassemble_exactly() -> None:
    model = Phi3ForCausalLM(tiny_phi3_config()).eval()
    attention = model.model.layers[0].self_attn
    views = projection_views(attention)
    assert views.q_weight.shape == (64, 64)
    assert views.k_weight.shape == (32, 64)
    assert views.v_weight.shape == (32, 64)
    attention.qkv_proj.weight.requires_grad_(False)
    q_proj, k_proj, v_proj = materialize_qkv(attention)
    assert not any(module.weight.requires_grad for module in (q_proj, k_proj, v_proj))
    hidden = torch.randn(2, 3, 64)
    expected = attention.qkv_proj(hidden)
    actual = torch.cat((q_proj(hidden), k_proj(hidden), v_proj(hidden)), dim=-1)
    torch.testing.assert_close(actual, expected, atol=0, rtol=0)


def test_phi3_low_rank_incremental_cache_matches_native() -> None:
    torch.manual_seed(3)
    original = Phi3ForCausalLM(tiny_phi3_config()).eval()
    compressed = copy.deepcopy(original)
    _install_low_rank(compressed, rank=32)
    prefix = torch.tensor([[1, 4, 7]])
    original_prefix = original(prefix, use_cache=True)
    compressed_prefix = compressed(prefix, use_cache=True)
    token = torch.tensor([[8]])
    original_next = original(token, past_key_values=original_prefix.past_key_values, use_cache=True)
    compressed_next = compressed(
        token, past_key_values=compressed_prefix.past_key_values, use_cache=True
    )
    torch.testing.assert_close(compressed_next.logits, original_next.logits, atol=3e-5, rtol=3e-5)


def _write_sidecar_manifest(path, base, method):
    import json

    (path / "artifact.json").write_text(
        json.dumps({"method": method, "model": {"id": str(base), "revision": None}})
    )


def test_phi3_low_rank_sidecar_round_trip(tmp_path) -> None:
    base = tmp_path / "base"
    artifact = tmp_path / "compressed"
    model = Phi3ForCausalLM(tiny_phi3_config()).eval()
    model.save_pretrained(base)
    compressed = copy.deepcopy(model)
    _install_low_rank(compressed, rank=32)
    artifact.mkdir()
    compressed.config.save_pretrained(artifact)
    torch.save(attention_states(compressed), artifact / "phi3_attention_state.pt")
    _write_sidecar_manifest(artifact, base, "learned_qr")
    loaded = load_low_rank_model(
        str(artifact),
        config=compressed.config,
        rank_config=[[32, 32], [32, 32]],
        device_map="cpu",
        torch_dtype=torch.float32,
    ).eval()
    inputs = torch.tensor([[1, 5, 9]])
    attention = loaded.model.layers[0].self_attn
    assert attention.qkv_low_proj is not None
    assert attention.q_proj is None
    assert attention.k_proj_low is None
    assert attention.v_proj_low is None
    torch.testing.assert_close(
        loaded(inputs).logits, compressed(inputs).logits, atol=3e-5, rtol=3e-5
    )
    serialized = attention_states(loaded)
    assert "qkv_low_proj.weight" not in serialized[0]
    assert "q_proj.weight" in serialized[0]
    assert "k_proj_low.weight" in serialized[0]
    assert "v_proj_low.weight" in serialized[0]


def test_phi3_palu_sidecar_round_trip(tmp_path) -> None:
    base = tmp_path / "base"
    artifact = tmp_path / "compressed"
    model = Phi3ForCausalLM(tiny_phi3_config()).eval()
    model.save_pretrained(base)
    compressed = copy.deepcopy(model)
    _install_palu(compressed, rank=32)
    payload = {"layers": [{"k": [32], "v": [32]}] * 2}
    artifact.mkdir()
    compressed.config.save_pretrained(artifact)
    torch.save(attention_states(compressed), artifact / "phi3_attention_state.pt")
    _write_sidecar_manifest(artifact, base, "palu")
    loaded = load_palu_model(
        str(artifact),
        config=compressed.config,
        palu_config=payload,
        device_map="cpu",
        torch_dtype=torch.float32,
    ).eval()
    inputs = torch.tensor([[1, 6, 10]])
    attention = loaded.model.layers[0].self_attn
    assert attention.qkv_low_proj is not None
    assert attention.q_proj is None
    assert attention.k_proj.down is None
    assert attention.v_proj.down is None
    torch.testing.assert_close(
        loaded(inputs).logits, compressed(inputs).logits, atol=3e-5, rtol=3e-5
    )
    serialized = attention_states(loaded)
    assert "qkv_low_proj.weight" not in serialized[0]
    assert "q_proj.weight" in serialized[0]
    assert "k_proj.down.weight" in serialized[0]
    assert "v_proj.down.weight" in serialized[0]


def test_phi3_palu_grouped_reconstruction_accepts_noncontiguous_input() -> None:
    model = Phi3ForCausalLM(tiny_phi3_config()).eval()
    for index, layer in enumerate(model.model.layers):
        source = layer.self_attn
        target = Phi3PaluAttention(model.config, index, {"k": [8, 8], "v": [8, 8]})
        _, key, value = initialize_q_from_source(target, source)
        covariance = torch.eye(model.config.hidden_size)
        target.k_proj = GroupedLowRankProjection.from_linear_whiten(key, [8, 8], covariance)
        target.v_proj = GroupedLowRankProjection.from_linear_whiten(value, [8, 8], covariance)
        fuse_value_projection(target, source.o_proj, target.v_proj)
        layer.self_attn = target

    output = model(torch.tensor([[1, 2, 3, 4]]), use_cache=False)
    assert output.logits.shape == (1, 4, model.config.vocab_size)
    assert torch.isfinite(output.logits).all()


def test_phi3_palu_incremental_cache_matches_native() -> None:
    torch.manual_seed(4)
    original = Phi3ForCausalLM(tiny_phi3_config()).eval()
    compressed = copy.deepcopy(original)
    _install_palu(compressed, rank=32)
    prefix = torch.tensor([[1, 3, 5]])
    original_prefix = original(prefix, use_cache=True)
    compressed_prefix = compressed(prefix, use_cache=True)
    token = torch.tensor([[7]])
    original_next = original(token, past_key_values=original_prefix.past_key_values, use_cache=True)
    compressed_next = compressed(
        token, past_key_values=compressed_prefix.past_key_values, use_cache=True
    )
    torch.testing.assert_close(compressed_next.logits, original_next.logits, atol=4e-5, rtol=4e-5)


def test_phi3_palu_refinement_standalone_layer_builds_rope() -> None:
    model = Phi3ForCausalLM(tiny_phi3_config()).eval()
    _install_palu(model, rank=32)
    hidden = torch.randn(1, 4, model.config.hidden_size)
    positions = torch.arange(4).unsqueeze(0)
    output = _target_forward(model.model.layers[0], hidden, None, positions)
    assert output.shape == hidden.shape
    assert torch.isfinite(output).all()


def test_phi3_cache_accepts_different_key_and_value_ranks() -> None:
    model = Phi3ForCausalLM(tiny_phi3_config()).eval()
    for index, layer in enumerate(model.model.layers):
        source = layer.self_attn
        target = Phi3LowRankAttention(model.config, index, 16, 24)
        initialize_q_from_source(target, source)
        layer.self_attn = target
    output = model(torch.tensor([[1, 2, 3]]), use_cache=True)
    assert output.past_key_values.layers[0].keys.shape[-1] == 8
    assert output.past_key_values.layers[0].values.shape[-1] == 12


@pytest.mark.parametrize("kind", ["low_rank", "palu"])
@pytest.mark.parametrize("dtype", [torch.bfloat16, torch.float16])
def test_phi3_compressed_rope_preserves_fp32_frequencies(kind, dtype) -> None:
    config = tiny_phi3_config()
    if kind == "low_rank":
        attention = Phi3LowRankAttention(config, 0, 32, 32)
    else:
        attention = Phi3PaluAttention(config, 0, {"k": [16], "v": [16]})
    reference = Phi3RotaryEmbedding(config)
    # Repeat conversions to catch a fix that merely widens already rounded values.
    attention.to(dtype=dtype).float().to(dtype=dtype)
    assert next(attention.parameters()).dtype == dtype
    for name in ("inv_freq", "original_inv_freq"):
        actual = getattr(attention.rotary_emb, name)
        assert actual.dtype == torch.float32
        torch.testing.assert_close(actual, getattr(reference, name), atol=0, rtol=0)
    positions = torch.tensor([[0, 1024, 8192, 14336]])
    hidden = torch.zeros(1, 4, config.hidden_size, dtype=dtype)
    actual_cos, actual_sin = attention.rotary_emb(hidden, positions)
    reference_cos, reference_sin = reference(hidden, positions)
    torch.testing.assert_close(actual_cos, reference_cos, atol=0, rtol=0)
    torch.testing.assert_close(actual_sin, reference_sin, atol=0, rtol=0)


@pytest.mark.parametrize("kind", ["low_rank", "palu"])
def test_phi3_bf16_sidecar_cached_prefill_and_decode_match_uncached(tmp_path, kind) -> None:
    torch.manual_seed(42)
    config = tiny_phi3_config()
    config.max_position_embeddings = 2048
    config._attn_implementation = "sdpa"
    base = tmp_path / "base"
    artifact = tmp_path / "compressed"
    original = Phi3ForCausalLM(config).eval()
    original.save_pretrained(base)
    compressed = copy.deepcopy(original)
    if kind == "low_rank":
        _install_low_rank(compressed, rank=32)
        method = "learned_qr"
    else:
        _install_palu(compressed, rank=16)
        method = "palu"
    artifact.mkdir()
    torch.save(attention_states(compressed), artifact / "phi3_attention_state.pt")
    _write_sidecar_manifest(artifact, base, method)
    load_kwargs = {"config": config, "device_map": "cpu", "torch_dtype": torch.bfloat16}
    if kind == "low_rank":
        loaded = load_low_rank_model(
            str(artifact), rank_config=[[32, 32]] * 2, **load_kwargs
        ).eval()
    else:
        loaded = load_palu_model(
            str(artifact), palu_config={"layers": [{"k": [16], "v": [16]}] * 2}, **load_kwargs
        ).eval()
    for layer in loaded.model.layers:
        assert layer.self_attn.qkv_low_proj is not None
        assert layer.self_attn.rotary_emb.inv_freq.dtype == torch.float32
        assert not any("inv_freq" in key for key in layer.self_attn.state_dict())

    tokens = torch.randint(3, config.vocab_size, (1, 512))
    with torch.inference_mode():
        prefill = loaded(tokens, attention_mask=torch.ones_like(tokens), use_cache=True)
        reference = loaded(tokens, attention_mask=torch.ones_like(tokens), use_cache=False)
        torch.testing.assert_close(prefill.logits, reference.logits, atol=0, rtol=0)
        cache = prefill.past_key_values
        for _ in range(4):
            token = reference.logits[:, -1].argmax(dim=-1, keepdim=True)
            tokens = torch.cat((tokens, token), dim=-1)
            mask = torch.ones_like(tokens)
            cached = loaded(
                token, attention_mask=mask, past_key_values=cache, use_cache=True
            )
            cache = cached.past_key_values
            reference = loaded(tokens, attention_mask=mask, use_cache=False)
            actual_logits = cached.logits[:, -1].float()
            reference_logits = reference.logits[:, -1].float()
            relative_error = (
                torch.linalg.vector_norm(actual_logits - reference_logits)
                / torch.linalg.vector_norm(reference_logits).clamp_min(1e-12)
            )
            # BF16 GEMMs differ between one-token decoding and full recomputation.
            assert relative_error < 0.02
            assert cache.get_seq_length() == tokens.shape[-1]


def test_phi3_learned_qr_training_layer_full_rank_equivalence() -> None:
    from types import SimpleNamespace

    from transformers.models.phi3.modeling_phi3 import Phi3RotaryEmbedding

    import aftermath_kv.training.learned_qr  # noqa: F401
    from aftermath_kv.models.decompose_modules import Phi3LearnedQRAttnDecoderLayer

    torch.manual_seed(5)
    config = tiny_phi3_config()
    config._attn_implementation = "sdpa"
    model = Phi3ForCausalLM(config).eval()
    source = model.model.layers[0]
    identity = torch.eye(16)
    target = Phi3LearnedQRAttnDecoderLayer(
        source, SimpleNamespace(), identity, 32, identity, 32, model.config, 0
    ).eval()
    hidden = torch.randn(1, 4, 64)
    positions = torch.arange(4).unsqueeze(0)
    embeddings = Phi3RotaryEmbedding(model.config)(hidden, positions)
    reference = source(hidden, position_ids=positions, position_embeddings=embeddings)
    actual = target(hidden, position_ids=positions, position_embeddings=embeddings)
    torch.testing.assert_close(actual, reference, atol=2e-5, rtol=2e-5)
