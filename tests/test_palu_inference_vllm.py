"""Real-engine tests keep the HF oracle in its independently pinned environment."""

import importlib.util
import json
import os
import subprocess
from pathlib import Path

import pytest
import torch

pytestmark = [pytest.mark.integration, pytest.mark.gpu]


def test_palu_loader_preserves_attention_names_and_stacks_mlp():
    """Exercise the inherited Llama loader without GPU/engine initialization."""
    from types import SimpleNamespace
    from unittest.mock import patch

    from palu_vllm.model import PaluForCausalLM
    from torch import nn
    from vllm.model_executor.models.llama import LlamaForCausalLM, LlamaModel

    base = LlamaModel.__new__(LlamaModel)
    nn.Module.__init__(base)
    base.layers = nn.ModuleList([nn.Module()])
    layer = base.layers[0]
    layer.self_attn = nn.Module()
    layer.self_attn.q_proj = nn.Linear(2, 2, bias=False)
    for name in ("k_proj", "v_proj"):
        projection = nn.Module()
        projection.down = nn.Linear(2, 1, bias=False)
        if name == "k_proj":
            projection.up = nn.Parameter(torch.zeros(1, 2, 1))
        setattr(layer.self_attn, name, projection)
    layer.mlp = nn.Module()
    layer.mlp.gate_up_proj = nn.Linear(2, 4, bias=False)

    def stacked_loader(param, value):
        shard_id = value.shard_id
        with torch.no_grad():
            param[2 * shard_id : 2 * (shard_id + 1)].copy_(value)

    layer.mlp.gate_up_proj.weight.weight_loader = stacked_loader

    def init_base(self, **kwargs):
        nn.Module.__init__(self)
        self.model = base

    config = SimpleNamespace(
        parallel_config=SimpleNamespace(tensor_parallel_size=1, pipeline_parallel_size=1),
        cache_config=SimpleNamespace(
            enable_prefix_caching=False, sliding_window=None, block_size=16, cache_dtype="auto"
        ),
        quant_config=None,
        speculative_config=None,
        model_config=SimpleNamespace(
            dtype=torch.float16,
            hf_config=SimpleNamespace(
                palu_engine={"storage_dtype": "float16", "numerics": "native"}
            ),
        ),
    )
    with patch.object(LlamaForCausalLM, "__init__", init_base):
        model = PaluForCausalLM(vllm_config=config)
    weights = {
        "model.layers.0.self_attn.q_proj.weight": torch.full((2, 2), 1.0),
        "model.layers.0.self_attn.k_proj.down.weight": torch.full((1, 2), 2.0),
        "model.layers.0.self_attn.k_proj.up": torch.full((1, 2, 1), 3.0),
        "model.layers.0.self_attn.v_proj.down.weight": torch.full((1, 2), 4.0),
        "model.layers.0.mlp.gate_proj.weight": torch.full((2, 2), 5.0),
        "model.layers.0.mlp.up_proj.weight": torch.full((2, 2), 6.0),
        "model.layers.0.self_attn.v_proj.up": torch.zeros(1, 2, 1),
    }
    loaded = model.load_weights(iter(weights.items()))
    params = dict(model.named_parameters())
    for name, value in weights.items():
        if name in params:
            assert name in loaded
            torch.testing.assert_close(params[name], value)
    torch.testing.assert_close(layer.mlp.gate_up_proj.weight[:2], torch.full((2, 2), 5.0))
    torch.testing.assert_close(layer.mlp.gate_up_proj.weight[2:], torch.full((2, 2), 6.0))


@pytest.mark.skipif(
    importlib.util.find_spec("vllm") is None
    or not torch.cuda.is_available()
    or not os.environ.get("PALU_REFERENCE_PYTHON"),
    reason="Isolated vLLM env, CUDA and PALU_REFERENCE_PYTHON required",
)
@pytest.mark.parametrize("family", ["qwen3", "llama"])
@pytest.mark.parametrize(
    "backend", ["sdpa", "triton_decode", "triton_materialized", "triton_epilogue",
                "triton_compatible8", "triton_compatible8_materialized"]
)
def test_tiny_engine_cached_logits_match_exported_checkpoint(tmp_path, family, backend):
    from palu_vllm.bundle import export_bundle
    from palu_vllm.validation import validate

    root = Path(__file__).resolve().parents[1]
    # Resolving the executable symlink bypasses the virtual environment.
    python = Path(os.environ["PALU_REFERENCE_PYTHON"]).expanduser().absolute()
    source = tmp_path / "checkpoint"
    subprocess.run(
        [
            str(python),
            "-m",
            "aftermath_kv.runtime.inference_reference",
            "--tiny-fixture",
            str(source),
            "--family",
            family,
        ],
        cwd=root,
        check=True,
    )
    bundle = tmp_path / "bundle"
    export_bundle(source, bundle)
    # The fixture vocabulary is synthetic, not English. Exercise varied valid
    # tokens directly rather than relying on production prompt tokenization.
    tokens_file = tmp_path / "prompt_ids.json"
    tokens_file.write_text(json.dumps(list(range(3, 23))))
    report = validate(
        bundle,
        python,
        tmp_path / "validation",
        lengths=[20],
        steps=8,
        tokens_file=tokens_file,
        backend=backend,
        max_num_batched_tokens=16,
        kv_cache_memory_bytes=32 * 1024 * 1024,
    )
    assert report["status"] == "passed"
    assert report["storage"]["logical_bytes_per_token"] == 2 * (40 + 56 + 48 + 64)
    assert (
        report["storage"]["physical_bytes_per_token"]
        >= report["storage"]["logical_bytes_per_token"]
    )
