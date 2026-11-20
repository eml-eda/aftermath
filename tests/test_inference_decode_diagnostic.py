"""Fast CPU tests for saved-prefix diagnostic alignment and numerical controls."""

import pytest
import torch

from aftermath_kv.research.inference_decode_diagnostic import (
    comparison_rows,
    numerical_mode,
    summarize,
)


def test_comparisons_identify_cached_only_error():
    expected = torch.tensor([[1.0, 2.0], [3.0, 4.0]])
    cached = expected.clone()
    cached[1, 1] += 1
    cases = [{"prompt_ids": [5, 6], "generated_ids": [7, 8], "engine_logits": expected}]
    references = [{"cached_logits": cached, "uncached_logits": dict(enumerate(expected))}]
    rows = comparison_rows(cases, references, "sdpa_default")
    summaries = {r["comparison"]: r for r in summarize(rows, 0.01)}
    assert summaries["engine_vs_uncached"]["maximum_relative_l2"] == 0
    assert summaries["cached_vs_uncached"]["first_failing_step"] == 1
    assert summaries["engine_vs_cached"]["worst_step"] == 1
    assert rows[-1]["prefix_length"] == 3


def test_strict_mode_restores_numerical_flags_after_failure():
    backend = torch.backends.cuda.matmul
    before = backend.allow_fp16_reduced_precision_reduction
    with pytest.raises(RuntimeError), numerical_mode(True):
        assert not backend.allow_fp16_reduced_precision_reduction
        assert not backend.allow_bf16_reduced_precision_reduction
        raise RuntimeError("test")
    assert backend.allow_fp16_reduced_precision_reduction == before


def test_rejects_misaligned_saved_logits():
    cases = [{"prompt_ids": [1], "generated_ids": [2, 3], "engine_logits": torch.ones(3, 4)}]
    references = [{"cached_logits": torch.ones(2, 4), "uncached_logits": {}}]
    with pytest.raises(ValueError, match="not aligned"):
        comparison_rows(cases, references, "sdpa_default")
