"""No-download CPU forward/backward and cached-decode check on a tiny model."""

import json

import torch
from transformers import Qwen3Config

from aftermath_kv.models.modeling_qwen3_palu import Qwen3PaluForCausalLM
from aftermath_kv.runtime.reproducibility import seed_everything
from aftermath_kv.training.palu import palu_trainable_parameters


def run() -> dict:
    seed_everything(1, deterministic=True)
    config = Qwen3Config(vocab_size=32, hidden_size=32, intermediate_size=48,
                        num_hidden_layers=2, num_attention_heads=4,
                        num_key_value_heads=2, head_dim=8, attention_bias=False)
    config._attn_implementation = "sdpa"
    ranks = {"schema_version": 1, "method": "palu", "actual_ratio": .5,
             "head_group_size": 2, "layers": [{"k": [8], "v": [8]}] * 2}
    model = Qwen3PaluForCausalLM(config, palu_config=ranks).float().eval()
    model.requires_grad_(False)
    parameters = []
    for layer in model.model.layers:
        parameters.extend(palu_trainable_parameters(layer))
    for parameter in parameters:
        parameter.requires_grad_(True)
    optimizer = torch.optim.AdamW(parameters, lr=1e-4, weight_decay=0)
    tokens = torch.tensor([[1, 3, 5, 7, 9, 11]])
    logits = model(tokens, use_cache=False).logits
    loss = torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, 32), tokens[:, 1:].reshape(-1))
    loss.backward()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in parameters):
        raise AssertionError("Non-finite factor gradients")
    if not any(p.grad is not None and p.grad.norm() > 0 for p in parameters):
        raise AssertionError("No trainable-factor gradient")
    optimizer.step()
    with torch.no_grad():
        full = model(tokens, use_cache=False).logits[:, -1]
        prefix = model(tokens[:, :-1], use_cache=True)
        decoded = model(tokens[:, -1:], past_key_values=prefix.past_key_values, use_cache=True).logits[:, -1]
        torch.testing.assert_close(full, decoded, rtol=2e-4, atol=2e-5)
    return {"status": "succeeded", "device": "cpu", "dtype": "float32",
            "loss": float(loss.detach()), "trainable_parameters": sum(p.numel() for p in parameters),
            "cached_decode_max_error": float((full - decoded).abs().max())}


def main() -> None:
    print(json.dumps(run(), indent=2))


if __name__ == "__main__":
    main()
