from types import SimpleNamespace

import pytest
import torch

from aftermath_kv.decomposition.palu import GroupedLowRankProjection
from aftermath_kv.evaluation.evaluate import (
    configure_eval_devices,
    reset_eval_memory_stats,
    setup_parser,
)


def test_memory_reset_initializes_cuda_first(monkeypatch):
    calls = []
    monkeypatch.setattr(torch.cuda, "init", lambda: calls.append("init"))
    monkeypatch.setattr(torch.cuda, "get_device_properties", lambda device: calls.append(("properties", device)))
    monkeypatch.setattr(torch.cuda, "reset_peak_memory_stats", lambda device: calls.append(("reset", device)))
    reset_eval_memory_stats([])
    assert calls == []
    reset_eval_memory_stats([0, 1])
    assert calls == ["init", ("properties", 0), ("reset", 0), ("properties", 1), ("reset", 1)]


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_memory_reset_in_fresh_cuda_process():
    import subprocess
    import sys

    subprocess.run([sys.executable, "-c", "from aftermath_kv.evaluation.evaluate import reset_eval_memory_stats; "
                    "import torch; assert not torch.cuda.is_initialized(); "
                    "reset_eval_memory_stats([0]); assert torch.cuda.is_initialized()"], check=True)


def test_cpu_offload_exposes_only_the_requested_gpu(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _: SimpleNamespace(total_memory=96 * 1024**3))
    args = setup_parser().parse_args(["--model_path", "local", "--cpu_offload", "--device", "0"])
    mapping, budgets, device, devices = configure_eval_devices(args)
    assert mapping == "auto"
    assert budgets == {0: "80GiB", "cpu": "64GiB"}
    assert device == torch.device("cuda:0")
    assert devices == [0]
    assert 1 not in budgets


@pytest.mark.parametrize("options", [
    ["--multigpu"], ["--gpu_memory_gib", "96"],
    ["--gpu_memory_gib", "0"], ["--cpu_memory_gib", "0"],
])
def test_offload_rejects_unsafe_budgets_or_multi_gpu(monkeypatch, options):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_properties",
                        lambda _: SimpleNamespace(total_memory=96 * 1024**3))
    args = setup_parser().parse_args(["--model_path", "local", "--cpu_offload", *options])
    with pytest.raises(ValueError):
        configure_eval_devices(args)


def test_projection_accessors_invoke_hooks_and_keep_same_algebra():
    projection = GroupedLowRankProjection(8, 4, [3, 3])
    inputs = torch.randn(1, 5, 8)
    calls = []
    handle = projection.register_forward_pre_hook(
        lambda module, args, kwargs: calls.append(kwargs.get("operation", "full")),
        with_kwargs=True,
    )
    latents = projection.project(inputs)
    reconstructed = projection.reconstruct(latents)
    full = projection(inputs)
    handle.remove()
    assert calls == ["project", "reconstruct", "full"]
    expected_latents = projection.down(inputs).view(1, 5, 2, 3)
    expected = torch.einsum("...gr,gdr->...gd", expected_latents, projection.up)
    torch.testing.assert_close(latents, expected_latents)
    torch.testing.assert_close(reconstructed, expected)
    torch.testing.assert_close(full, expected.flatten(-2))


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required for dispatch equivalence")
def test_offloaded_palu_layer_matches_single_gpu_logits():
    from accelerate import dispatch_model
    from transformers import Qwen3Config

    from aftermath_kv.models.modeling_qwen3_palu import Qwen3PaluForCausalLM

    torch.manual_seed(1)
    config = Qwen3Config(
        vocab_size=128, hidden_size=64, intermediate_size=96, num_hidden_layers=2,
        num_attention_heads=4, num_key_value_heads=2, head_dim=16,
        attention_dropout=0.0, bos_token_id=1, eos_token_id=None, pad_token_id=0,
    )
    config._attn_implementation = "sdpa"
    ranks = {"k": [16, 16], "v": [32]}
    model = Qwen3PaluForCausalLM(config, palu_config={"layers": [ranks, ranks]})
    model = model.to(device="cuda:0", dtype=torch.bfloat16).eval()
    tokens = torch.tensor([[1, 2, 3, 4, 5]], device="cuda:0")
    with torch.no_grad():
        reference = model(tokens, use_cache=False).logits.detach().clone()
    model.model.layers[1].cpu()
    model = dispatch_model(model, device_map={
        "model.embed_tokens": 0, "model.layers.0": 0, "model.layers.1": "cpu",
        "model.norm": 0, "lm_head": 0,
    })
    with torch.no_grad():
        prediction = model(tokens, use_cache=False).logits
    assert torch.isfinite(prediction).all()
    torch.testing.assert_close(prediction, reference, rtol=1e-5, atol=1e-5)
