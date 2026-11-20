import torch
from transformers import LlamaConfig, LlamaForCausalLM

from aftermath_kv.models.matryoshka_runtime import replace_attention_modules


def test_collection_initialization_and_student_gradients_are_finite() -> None:
    config = LlamaConfig(
        vocab_size=32,
        hidden_size=32,
        intermediate_size=64,
        num_hidden_layers=1,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=8,
        attention_bias=False,
    )
    config._attn_implementation = "eager"
    model = LlamaForCausalLM(config).eval()
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    modules = replace_attention_modules(model, trainable=True)
    attention = modules[0]
    input_ids = torch.tensor([[1, 2, 3, 4]])

    attention.mode = "collect"
    with torch.no_grad():
        model(input_ids, use_cache=False)
    attention.finalize_statistics()
    assert torch.isfinite(attention.key_mean).all()
    assert torch.isfinite(attention.value_mean).all()

    attention.sampled_rank_k = [4, 8]
    attention.sampled_rank_v = [8, 4]
    attention.mode = "student"
    loss = model(input_ids, use_cache=False).logits.square().mean()
    loss.backward()
    assert attention.key_factor.raw.grad is not None
    assert attention.value_factor.raw.grad is not None
    assert torch.isfinite(attention.key_factor.raw.grad).all()
    assert torch.isfinite(attention.value_factor.raw.grad).all()
