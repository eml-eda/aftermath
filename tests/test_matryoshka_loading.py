import torch
from transformers import LlamaConfig, LlamaForCausalLM

from aftermath_kv.models.matryoshka_runtime import MatryoshkaAttention
from aftermath_kv.runtime.matryoshka_loading import load_matryoshka_model


def test_exported_runtime_state_loads_and_generates_with_latent_cache(tmp_path) -> None:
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
    original = LlamaForCausalLM(config).eval()
    original.save_pretrained(tmp_path)
    identity = torch.eye(8).repeat(2, 1, 1)
    zeros = torch.zeros(2, 8)
    torch.save(
        {
            "schema_version": 1,
            "layers": [
                {
                    "key_basis": identity,
                    "value_basis": identity,
                    "key_mean": zeros,
                    "value_mean": zeros,
                    "rank_k": 4,
                    "rank_v": 4,
                }
            ],
        },
        tmp_path / "matryoshka_state.pt",
    )
    loaded = load_matryoshka_model(tmp_path, config=config).eval()
    assert isinstance(loaded.model.layers[0].self_attn, MatryoshkaAttention)
    output = loaded(torch.tensor([[1, 2, 3]]), use_cache=True)
    assert output.past_key_values.layers[0].keys.shape == (1, 2, 3, 4)
    decoded = loaded(
        torch.tensor([[4]]), past_key_values=output.past_key_values, use_cache=True
    )
    assert decoded.logits.shape == (1, 1, 32)
