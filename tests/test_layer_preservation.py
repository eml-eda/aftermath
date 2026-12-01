import copy
import json
from types import SimpleNamespace

import pytest
import torch
from transformers import LlamaConfig, Qwen3Config
from transformers.models.llama.modeling_llama import LlamaDecoderLayer
from transformers.models.qwen3.modeling_qwen3 import Qwen3DecoderLayer

from aftermath_kv.evaluation.layer_preservation import (
    PreservationMetrics,
    evaluate_layer_pair,
    run,
    validate_pair,
)
from aftermath_kv.reporting.preservation import read_results, report


def test_global_frobenius_and_token_cosine():
    metrics = PreservationMetrics()
    a = torch.tensor([[[1., 0.], [0., 2.]]])
    b = a * .5
    metrics.update(a, b, a, b)
    result = metrics.result()
    assert result["decoder_relative_frobenius"] == pytest.approx(.5)
    assert result["attention_relative_frobenius"] == pytest.approx(.5)
    assert result["decoder_cosine"] == pytest.approx(1.)
    assert result["tokens"] == 2
    with pytest.raises(ValueError, match="non-finite"):
        metrics.update(a, b * float("nan"), a, b)


@pytest.mark.parametrize("family", ["llama", "qwen"])
def test_identical_layers_and_all_samples(family):
    config_cls, layer_cls = ((LlamaConfig, LlamaDecoderLayer) if family == "llama" else
                             (Qwen3Config, Qwen3DecoderLayer))
    config = config_cls(hidden_size=32, intermediate_size=48, num_hidden_layers=1,
                        num_attention_heads=4, num_key_value_heads=2, head_dim=8)
    config._attn_implementation = "sdpa"
    source = layer_cls(config, layer_idx=0).eval()
    target = copy.deepcopy(source)
    inputs = torch.randn(7, 9, 32)
    result, propagated = evaluate_layer_pair(source, target, inputs, config=config,
        family=family, layer_index=0, device=torch.device("cpu"))
    assert result["attention_relative_frobenius"] == 0
    assert result["decoder_relative_frobenius"] == 0
    assert result["decoder_cosine"] == pytest.approx(1.)
    assert result["tokens"] == 63
    assert propagated.shape == inputs.shape
    assert not source.self_attn._forward_hooks and not target.self_attn._forward_hooks


def test_rank_profile_control_and_dry_run(tmp_path, capsys):
    profile = {"layers": [{"k": [4], "v": [4]}]}
    validate_pair(profile, profile)
    with pytest.raises(ValueError, match="identical"):
        validate_pair(profile, {"layers": [{"k": [3], "v": [4]}]})
    for method in ("palu", "ours"):
        path = tmp_path / method
        path.mkdir()
        (path / "palu_config.json").write_text(json.dumps(profile))
    run(SimpleNamespace(palu=tmp_path / "palu", ours=tmp_path / "ours", recalkv=None,
        model="example", revision="pinned", nsamples=64, seqlen=2048, dry_run=True))
    assert json.loads(capsys.readouterr().out)["nsamples"] == 64


def diagnostic_fixture(tmp_path):
    protocol = {"model": "tiny", "nsamples": 2, "seqlen": 8, "num_layers": 3}
    rows = [{"method": method, "layer": layer, "samples": 2, "tokens": 16,
             "attention_relative_frobenius": .2, "decoder_relative_frobenius": .1,
             "decoder_cosine": .99}
            for method in ("palu", "aftermath") for layer in range(3)]
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"status": "succeeded", "protocol": protocol, "rows": rows}))
    return path
def test_preservation_exports_only_numerical_results(tmp_path):
    source = diagnostic_fixture(tmp_path)
    report(source)
    assert (tmp_path / "per_layer.csv").is_file()
    assert (tmp_path / "summary.csv").is_file()
    assert not list(tmp_path.glob("*.pdf"))


@pytest.mark.parametrize("failure", ["partial_layer", "partial_samples", "nan"])
def test_reader_rejects_incomplete_or_invalid_metrics(tmp_path, failure):
    source = diagnostic_fixture(tmp_path)
    data = json.loads(source.read_text())
    if failure == "partial_layer":
        data["rows"].pop()
    elif failure == "partial_samples":
        data["rows"][0]["samples"] = 1
    else:
        data["rows"][0]["decoder_cosine"] = float("nan")
    source.write_text(json.dumps(data))
    with pytest.raises(ValueError):
        read_results(source)
