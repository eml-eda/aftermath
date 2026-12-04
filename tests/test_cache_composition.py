import pytest
import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from aftermath_kv.cache.eviction import (
    CompositionPolicy,
    LatentBottleneck,
    install_composition,
    snapkv_scores,
)
from aftermath_kv.cache.quantization import QuantizedLatents, pack_codes, rotate, unpack_codes
from aftermath_kv.models.modeling_qwen3_palu import Qwen3PaluForCausalLM


def tiny(grouped=True):
    torch.manual_seed(5)
    config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=48,
                         num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, head_dim=8)
    config._attn_implementation = "sdpa"
    if not grouped:
        return Qwen3ForCausalLM(config).eval()
    payload = {"layers": [{"k": [12], "v": [12]} for _ in range(2)]}
    return Qwen3PaluForCausalLM(config, palu_config=payload).eval()


@pytest.mark.parametrize("width", [1, 3, 8, 13, 296])
def test_rotation(width):
    x = torch.randn(2, 3, width)
    torch.testing.assert_close(rotate(rotate(x, 3), 3, inverse=True), x, rtol=1e-5, atol=1e-6)


@pytest.mark.parametrize("grouped", [False, True])
@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("fixed_tokens", [False, True])
@torch.no_grad()
def test_combined_packed_eviction(grouped, bits, fixed_tokens):
    model = tiny(grouped)
    policy = CompositionPolicy(bits=bits, mode="evict", budget=0.5, window=2,
                               token_fraction=0.75 if fixed_tokens else None)
    install_composition(model, policy)
    output = model(torch.arange(1, 21)[None], use_cache=True)
    cache = output.past_key_values
    for layer, audit in cache.audit.items():
        assert isinstance(cache.entries[layer]["segments"][0][0], QuantizedLatents)
        assert cache.positions(layer).unique().numel() == audit["retained_high_tokens"]
        assert cache.positions(layer)[0, -1] == 19
        if fixed_tokens:
            assert audit["retained_high_tokens"] == 15
        else:
            assert audit["prompt_cache_bytes"] <= audit["budget_bytes"]
    original = cache.entries[0]["segments"][0][0].data.clone()
    output = model(torch.tensor([[21]]), past_key_values=cache, use_cache=True)
    assert cache.get_seq_length() == 21
    assert torch.isfinite(output.logits).all()
    assert torch.equal(original, cache.entries[0]["segments"][0][0].data)


def test_combined_matrix():
    from aftermath_kv.campaign.cache_combined import jobs

    matrix = jobs({"tasks": ["a", "b", "c", "d", "e"]})
    assert len(matrix) == 45
    assert len({str(sorted(row.items())) for row in matrix}) == 45


@pytest.mark.parametrize("grouped", [False, True])
@torch.no_grad()
def test_quantized_prefill_control_identical(grouped):
    model = tiny(grouped)
    tokens = torch.arange(1, 21)[None]
    restore = install_composition(model, CompositionPolicy(bits=4))
    reference = model(tokens, use_cache=True).logits
    restore()
    install_composition(model, CompositionPolicy(bits=4, mode="evict", token_fraction=0.75,
                                                 window=2))
    actual = model(tokens, use_cache=True).logits
    torch.testing.assert_close(actual, reference, rtol=0, atol=0)


@pytest.mark.parametrize("bits", [3, 4])
@pytest.mark.parametrize("width", [1, 3, 8, 13, 296])
def test_packing(bits, width):
    x = torch.randint(0, 2**bits, (2, 3, width), dtype=torch.uint8)
    packed = pack_codes(x, bits)
    assert packed.shape[-1] == (width * bits + 7) // 8
    assert torch.equal(unpack_codes(packed, width, bits), x)


@pytest.mark.parametrize("bits", [3, 4])
def test_upstream_quantizer_agreement(bits):
    # Independent expression from pinned ReCalKV quant.py, asym/group_size=0.
    x = torch.randn(2, 3, 17)
    low, high = x.amin(-1, keepdim=True), x.amax(-1, keepdim=True)
    scales = (high - low).clamp_min(1e-5) / (2**bits - 1)
    zero = (-low / scales).round().clamp(0, 2**bits - 1)
    expected = ((x / scales).round() + zero).clamp(0, 2**bits - 1)
    expected = (expected - zero) * scales
    torch.testing.assert_close(QuantizedLatents.encode(x, bits).decode(), expected)


@pytest.mark.parametrize("grouped", [False, True])
@torch.no_grad()
def test_none_equivalence_and_decode(grouped):
    model = tiny(grouped)
    tokens = torch.tensor([[1, 2, 3, 4, 5, 6]])
    expected = model(tokens, use_cache=False).logits
    restore = install_composition(model, CompositionPolicy())
    actual = model(tokens, use_cache=False).logits
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)
    prefill = model(tokens[:, :-1], use_cache=True)
    decoded = model(tokens[:, -1:], past_key_values=prefill.past_key_values, use_cache=True)
    torch.testing.assert_close(decoded.logits[:, -1], expected[:, -1], rtol=1e-5, atol=1e-6)
    restore()
    torch.testing.assert_close(model(tokens, use_cache=False).logits, expected)


@pytest.mark.parametrize("grouped", [False, True])
@torch.no_grad()
def test_eviction_budget_absolute_positions_and_generation(grouped):
    model = tiny(grouped)
    install_composition(model, CompositionPolicy(mode="evict", budget=0.5, window=2))
    tokens = torch.arange(1, 21)[None]
    output = model(tokens, use_cache=True)
    cache = output.past_key_values
    assert cache.get_seq_length() == 20
    assert cache.positions(0)[0, -1] == 19
    for audit in cache.audit.values():
        assert audit["prompt_cache_bytes"] <= audit["budget_bytes"]
        assert audit["retained_high_tokens"] < 20
    output = model(torch.tensor([[21]]), use_cache=True, past_key_values=cache)
    assert output.past_key_values.get_seq_length() == 21
    assert torch.isfinite(output.logits).all()
    generated = model.generate(tokens, max_new_tokens=3, do_sample=False)
    assert generated.shape == (1, 23)


@torch.no_grad()
def test_tiered_cache_no_duplicate_tokens():
    model = tiny()
    for layer in model.model.layers:
        layer.self_attn.tail_k = LatentBottleneck(1, 12, 2)
        layer.self_attn.tail_v = LatentBottleneck(1, 12, 2)
    install_composition(model, CompositionPolicy(mode="tiered", budget=0.5, window=2))
    output = model(torch.arange(1, 21)[None], use_cache=True)
    cache = output.past_key_values
    assert cache.positions(0).unique().numel() == 20
    for audit in cache.audit.values():
        assert audit["tail_tokens"] + audit["retained_high_tokens"] == 20
        assert audit["prompt_cache_bytes"] <= audit["budget_bytes"]
    result = model(torch.tensor([[22]]), past_key_values=cache, use_cache=True)
    assert torch.isfinite(result.logits).all()


def test_bottleneck_identity_and_gradient():
    adapter = LatentBottleneck(2, 8, 8)
    x = torch.randn(1, 2, 12, 8, requires_grad=True)
    result = adapter.decode(adapter.encode(x))
    torch.testing.assert_close(result, x)
    result.square().mean().backward()
    assert all(p.grad.isfinite().all() for p in adapter.parameters())


@torch.no_grad()
def test_two_tiers_use_one_softmax_reference():
    from aftermath_kv.cache.eviction import CompositionCache
    from aftermath_kv.models.modeling_qwen3_palu import _apply_rope

    attention = tiny().model.layers[0].self_attn
    attention.tail_k = LatentBottleneck(1, 12, 2)
    attention.tail_v = LatentBottleneck(1, 12, 2)
    attention.composition_policy = CompositionPolicy(mode="tiered", budget=0.5, window=2)
    from types import MethodType

    from aftermath_kv.cache.eviction import composition_forward

    attention.forward = MethodType(composition_forward, attention)
    cache = CompositionCache(attention.config, attention.composition_policy)
    attention(torch.randn(1, 20, 32), position_ids=torch.arange(20)[None], past_key_value=cache)
    hidden = torch.randn(1, 1, 32)
    actual = attention(hidden, position_ids=torch.tensor([[20]]), past_key_value=cache)[0]
    entry = cache.entries[0]
    high_k = torch.cat([pair[0] for pair in entry["segments"]], 2)
    high_v = torch.cat([pair[1] for pair in entry["segments"]], 2)
    low_k, low_v = entry["tail"]
    all_k = torch.cat((attention.tail_k.decode(low_k), high_k), 2)
    all_v = torch.cat((attention.tail_v.decode(low_v), high_v), 2)
    q = attention.q_norm(attention.q_proj(hidden).reshape(1, 1, 4, 8)).transpose(1, 2)
    k = attention.k_proj.reconstruct(all_k.transpose(1, 2)).reshape(1, -1, 2, 8)
    k = attention.k_norm(k).transpose(1, 2)
    q = _apply_rope(q, *attention.rotary_emb(q, torch.tensor([[20]])))
    k = _apply_rope(k, *attention.rotary_emb(k, cache.positions(0))).repeat_interleave(2, 1)
    weights = (q @ k.transpose(-1, -2) / 8**0.5).softmax(-1)
    expected = weights @ all_v.expand(-1, 4, -1, -1)
    expected = attention.o_proj(expected.transpose(1, 2).reshape(1, 1, -1))
    torch.testing.assert_close(actual, expected, rtol=1e-5, atol=1e-6)


def test_observation_scores_reference():
    q = torch.randn(1, 4, 12, 8)
    k = torch.randn_like(q)
    scores = snapkv_scores(q, k, window=3, kernel=5)
    logits = q[:, :, -3:] @ k.transpose(-1, -2) / 8**0.5
    mask = torch.arange(12)[None] > torch.arange(9, 12)[:, None]
    logits.masked_fill_(mask, -torch.inf)
    votes = logits.softmax(-1)[..., :-3].sum(-2)
    expected = torch.nn.functional.avg_pool1d(votes, 5, stride=1, padding=2).mean(1)
    torch.testing.assert_close(scores, expected)


@torch.no_grad()
def test_packed_cache_matches_fake_uncached():
    model = tiny()
    install_composition(model, CompositionPolicy(bits=3))
    tokens = torch.tensor([[1, 2, 3, 4]])
    expected = model(tokens, use_cache=False).logits
    actual = model(tokens, use_cache=True)
    torch.testing.assert_close(actual.logits, expected, rtol=1e-5, atol=1e-6)
    cache = actual.past_key_values
    assert cache.storage_breakdown()["total_bytes"] == cache.nbytes
    first_bytes = cache.entries[0]["segments"][0][0].data.clone()
    model(torch.tensor([[5]]), use_cache=True, past_key_values=cache)
    assert torch.equal(cache.entries[0]["segments"][0][0].data, first_bytes)


@torch.no_grad()
def test_reordered_keys_equivalence():
    model = tiny()
    for layer in model.model.layers:
        layer.self_attn.k_head_inverse = (1, 0)
    tokens = torch.tensor([[1, 2, 3, 4]])
    expected = model(tokens, use_cache=False).logits
    install_composition(model, CompositionPolicy())
    torch.testing.assert_close(model(tokens, use_cache=False).logits, expected,
                               rtol=1e-5, atol=1e-6)


@torch.no_grad()
def test_mqa_decode_equivalence():
    config = Qwen3Config(vocab_size=64, hidden_size=32, intermediate_size=48,
                         num_hidden_layers=1, num_attention_heads=4,
                         num_key_value_heads=1, head_dim=8)
    config._attn_implementation = "sdpa"
    model = Qwen3PaluForCausalLM(config, palu_config={"layers": [{"k": [8], "v": [8]}]}).eval()
    tokens = torch.tensor([[1, 2, 3, 4]])
    expected = model(tokens, use_cache=False).logits
    install_composition(model, CompositionPolicy())
    first = model(tokens[:, :-1], use_cache=True)
    actual = model(tokens[:, -1:], past_key_values=first.past_key_values, use_cache=True).logits
    torch.testing.assert_close(actual, expected[:, -1:], rtol=1e-5, atol=1e-6)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
@pytest.mark.parametrize("bits,mode", [(3, "none"), (4, "none"), (16, "evict"), (16, "tiered")])
@torch.no_grad()
def test_cuda_quantized_cache(bits, mode):
    model = tiny().to(device="cuda", dtype=torch.float16)
    for layer in model.model.layers:
        layer.self_attn.tail_k = LatentBottleneck(1, 12, 2).cuda()
        layer.self_attn.tail_v = LatentBottleneck(1, 12, 2).cuda()
    install_composition(model, CompositionPolicy(bits=bits, mode=mode, window=2, budget=0.5))
    generated = model.generate(torch.arange(1, 21, device="cuda")[None], max_new_tokens=2)
    assert generated.shape == (1, 22)
    assert model.composition_last_cache.nbytes > 0
