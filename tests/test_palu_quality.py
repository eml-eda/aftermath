"""Likelihoods must be scored before forcing tokens; offsets preserve softmax."""

import json
import math

import pytest
import torch

pytest.importorskip("palu_vllm")
from palu_vllm.quality import aggregate, distribution_metrics, force_token, token_score


def test_teacher_forcing_scores_original_distribution():
    logits = torch.tensor([[1.0, 2.0, -1.0], [-2.0, 1.0, 3.0]])
    targets = torch.tensor([2, 0])
    original = logits.clone()
    loss = token_score(logits, targets)
    expected = -logits.log_softmax(-1)[torch.arange(2), targets]
    torch.testing.assert_close(loss, expected)
    assert (loss > 2).all()
    forced = force_token(logits, targets)
    assert torch.equal(forced.argmax(-1), targets)
    assert torch.equal(logits, original)
    assert torch.equal(token_score(forced, targets), torch.zeros(2))


def test_offset_diagnostic_is_softmax_invariant():
    torch.manual_seed(123)
    logits = torch.randn(5, 32, dtype=torch.float64)
    metrics = distribution_metrics(logits + 7, logits)
    assert metrics["max_relative_l2"] > 1
    assert metrics["max_centered_relative_l2_same_denominator"] < 1e-14
    assert metrics["max_total_variation"] < 1e-14
    assert metrics["top1_agreement"] == 1


def test_perplexity_uses_token_weighted_nll():
    result = aggregate(
        [
            {"dataset": "wiki", "nll": [1.0, 3.0]},
            {"dataset": "wiki", "nll": [2.0]},
        ]
    )["wiki"]
    assert result["tokens"] == 3
    assert result["nll"] == 2
    assert result["perplexity"] == math.exp(2)


def test_quality_report_accepts_explicit_engine_backends(tmp_path):
    from palu_vllm.quality import report_results

    case = {"id": "held-out", "dataset": "wiki", "nll": [0.5, 0.75], "top1": [3, 4]}
    report = {
        "status": "complete", "token_manifest_sha256": "matched",
        "summary": aggregate([case]), "cases": [case],
        "generations": [{"id": "prompt", "metrics": {"max_relative_l2": 0.0}}],
    }
    for backend in ("hf", "triton_compatible8"):
        directory = tmp_path / backend
        directory.mkdir()
        (directory / "quality.json").write_text(json.dumps(report))
    report_results(tmp_path, ["triton_compatible8"])
    summary = json.loads((tmp_path / "summary.json").read_text())
    assert {row["backend"] for row in summary["perplexity"]} == {"hf", "triton_compatible8"}
    assert {row["backend"] for row in summary["generation"]} == {"triton_compatible8"}
    for invalid in ([], ["hf"], ["sdpa", "sdpa"]):
        with pytest.raises(ValueError, match="distinct engine backends"):
            report_results(tmp_path, invalid)


@pytest.mark.gpu
@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA required")
def test_tiny_teacher_forced_engine_matches_hf(tmp_path):
    import importlib.util
    import os
    import subprocess
    from pathlib import Path

    if importlib.util.find_spec("vllm") is None or not os.environ.get("PALU_REFERENCE_PYTHON"):
        pytest.skip("Isolated vLLM and reference environments required")
    from palu_vllm.bundle import canonical_hash, export_bundle
    from palu_vllm.quality import evaluate_engine

    python = Path(os.environ["PALU_REFERENCE_PYTHON"]).absolute()
    root = Path(__file__).resolve().parents[1]
    source, bundle = tmp_path / "source", tmp_path / "bundle"
    subprocess.run(
        [
            str(python),
            "-m",
            "aftermath_kv.runtime.inference_reference",
            "--tiny-fixture",
            str(source),
            "--family",
            "qwen3",
        ],
        cwd=root,
        check=True,
    )
    manifest = export_bundle(source, bundle)
    data = {
        "bundle_id": manifest["bundle_id"],
        "generation_steps": 8,
        "quality_cases": [{"id": "tiny", "dataset": "tiny", "tokens": list(range(3, 19))}],
        "generation_prompts": [{"id": "tiny-gen", "dataset": "tiny", "tokens": list(range(3, 23))}],
    }
    data["token_manifest_sha256"] = canonical_hash(data)
    request = tmp_path / "tokens.json"
    request.write_text(json.dumps(data))
    subprocess.run(
        [
            str(python),
            "-m",
            "palu_vllm.quality",
            "hf",
            "--bundle",
            str(bundle),
            "--manifest",
            str(request),
            "--output",
            str(tmp_path / "hf"),
        ],
        cwd=root,
        check=True,
    )
    expected = json.loads((tmp_path / "hf/quality.json").read_text())["cases"][0]["nll"]
    assert min(expected) > 1  # Loss cannot be the forced sampler's zero NLL.
    for backend in ("sdpa", "triton_decode"):
        evaluate_engine(
            bundle, request, tmp_path / backend, backend, tmp_path / "hf/generations.pt"
        )
        actual = json.loads((tmp_path / backend / "quality.json").read_text())["cases"][0]["nll"]
        torch.testing.assert_close(
            torch.tensor(actual), torch.tensor(expected), rtol=0.003, atol=0.003
        )
