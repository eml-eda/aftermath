import json
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Phi3Config,
    Phi3ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from aftermath_kv.campaign.short_benchmarks import experiment
from aftermath_kv.decomposition.eigen_budget import match_budget, write_profile


def test_budget_matching_only_uses_error_budget_and_respects_cache_limit():
    seen = []

    def evaluate(budget):
        seen.append(budget)
        return {"error_budget": budget, "achieved_ratio": max(0.3, 1 - 3 * budget)}

    selected = match_budget(0.6, evaluate)
    assert 0.59 <= selected["achieved_ratio"] <= 0.6
    assert len(seen) <= 12


def test_unreachable_original_rank_guard_fails_instead_of_uniform_fallback():
    with pytest.raises(RuntimeError, match="No uniform-rank fallback"):
        match_budget(0.5, lambda b: {"error_budget": b, "achieved_ratio": 0.65})


def test_budget_matching_reuses_existing_profiles_without_new_probe():
    history = [{"error_budget": 0.1, "achieved_ratio": 0.695}]
    assert match_budget(0.7, lambda b: pytest.fail("must reuse"), history=history) == history[0]


def test_all_weekend_model_configs_use_decoder_output_selection(tmp_path):
    for model in ("phi4_14b", "llama3_8b", "qwen3_8b", "qwen3_14b", "qwen3_32b"):
        options = experiment(tmp_path, model, "eigen", 0.7).method_options["eigen"]
        assert options["selection"] == "decoder_output"
        assert options["target_kv_ratios"] == [0.7]


def test_new_adapter_does_not_call_uniform_basis_extraction(tmp_path, monkeypatch):
    from aftermath_kv.methods import eigen

    commands = []
    metadata = []
    monkeypatch.setattr(eigen, "write_model_metadata", lambda context, path: metadata.append(path))
    config = experiment(tmp_path, "llama3_8b", "eigen", 0.7)
    context = SimpleNamespace(
        config=config, options=config.method_options["eigen"],
        model_name="Llama-3-8B",
        paths=SimpleNamespace(models=tmp_path / "models", state=tmp_path / "state", logs=tmp_path / "logs"),
        run_python=lambda *args: commands.append(args),
    )
    eigen.fit(context)
    eigen.build(context)
    assert len(commands) == 1
    assert commands[0][0] == "aftermath_kv.commands.eigen_budget"
    assert "--target_kv_ratio" in commands[0]
    assert metadata == [tmp_path / "models/target_kv_ratio_0.7"]


@pytest.mark.parametrize("family", ["llama", "qwen", "phi3"])
@pytest.mark.parametrize("device", ["cpu", pytest.param("cuda:0", marks=pytest.mark.gpu)])
def test_original_decoder_error_search_runs_on_tiny_models_cpu(tmp_path, family, device):
    from aftermath_kv.decomposition.eigen_attn import _eigenattn_common

    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    torch.manual_seed(12)
    common = dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    if family == "llama":
        config = LlamaConfig(**common)
        model = LlamaForCausalLM(config)
    elif family == "qwen":
        config = Qwen3Config(**common, head_dim=8)
        model = Qwen3ForCausalLM(config)
    else:
        config = Phi3Config(**common)
        model = Phi3ForCausalLM(config)
    model.eval()
    source_path = tmp_path / "source"
    model.save_pretrained(source_path)
    args = SimpleNamespace(nsamples=2, error_budget=0.02, eigen_attn_params={"threshold": 1.0})
    lm = SimpleNamespace(model=model, device=torch.device(device), _device=torch.device(device), seqlen=8)
    batches = [(torch.randint(3, 60, (1, 8)), None) for _ in range(2)]
    result = _eigenattn_common(lm, args, batches, logging.getLogger(__name__), family)
    report = tmp_path / "profile.json"
    write_profile(result, report, args.error_budget, args.eigen_layer_reports)
    payload = json.loads(report.read_text())
    assert len(payload["layers"]) == 2
    assert len(payload["rank_config"]) == 2
    assert 0 < payload["achieved_ratio"] <= 1
    assert all(layer["relative_decoder_output_error"] <= args.error_budget + 1e-6
               for layer in payload["layers"])
    # Exercise the actual export path, including Phi's attention-only sidecar.
    from aftermath_kv.artifacts import write_artifact_manifest
    from aftermath_kv.commands.main_training import _save_eigen_model
    from aftermath_kv.runtime.loading import load_low_rank_model

    output = tmp_path / "export"
    output.mkdir()
    lm.tokenizer = SimpleNamespace(save_pretrained=lambda path: None)
    export_args = SimpleNamespace(model=str(source_path), model_family=family,
                                  cache_dir=None, revision=None, attn_implementation="sdpa",
                                  save_dir=str(output))
    _save_eigen_model(lm, export_args, logging.getLogger(__name__))
    write_artifact_manifest(output, artifact_type="compressed_model", method_id="eigen",
                            model_id=str(source_path), model_revision=None,
                            rank_config=payload["rank_config"])
    reloaded = load_low_rank_model(str(output), rank_config=payload["rank_config"], config=config).eval()
    with torch.no_grad():
        prompt = reloaded(torch.tensor([[3, 4, 5]]), use_cache=True)
        decode = reloaded(torch.tensor([[6]]), past_key_values=prompt.past_key_values, use_cache=True)
    assert decode.logits.shape == (1, 1, 64)
    assert torch.isfinite(decode.logits).all()


def test_campaign_generator_uses_decoder_output_not_uniform():
    root = Path(__file__).resolve().parents[1]
    source = (root / "src/aftermath_kv/campaign/engine.py").read_text()
    assert "'selection = \"decoder_output\"'" in source
    assert "'selection = \"uniform\"'" not in source


def test_do_not_overwrite_uniform_eigen_checkpoint(tmp_path):
    from aftermath_kv.decomposition.eigen_budget import run

    output = tmp_path / "old_model"
    output.mkdir()
    (output / "model.safetensors").write_bytes(b"old-result")
    args = SimpleNamespace(model="tiny", net="llama", revision="pinned", dtype="float16",
                           calib_dataset="wikitext2", nsamples=2, seqlen=8, seed=1,
                           save_dir=output, target_kv_ratio=0.7)
    with pytest.raises(FileExistsError, match="preserve the uniform-rank results"):
        run(args)
    assert (output / "model.safetensors").read_bytes() == b"old-result"
