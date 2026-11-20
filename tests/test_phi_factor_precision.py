"""Small CPU checks for Phi factor-rounding diagnostics."""

import torch

from aftermath_kv.research.phi_factor_precision import attention_hidden_states, precision_metrics


def test_attention_hook_accepts_keyword_and_positional_hidden_states():
    hidden = torch.randn(1, 3, 4)
    assert attention_hidden_states((), {"hidden_states": hidden}) is hidden
    assert attention_hidden_states((hidden,), {}) is hidden


def test_full_rank_precision_metrics_separate_rounding_and_folding():
    generator = torch.Generator().manual_seed(7)
    weight = torch.randn(8, 12, generator=generator)
    inputs = torch.randn(5, 12, generator=generator)
    covariance = torch.eye(12)
    output = torch.randn(16, 16, generator=generator)

    metrics = precision_metrics(
        weight, covariance, inputs, group_size=4,
        output_weight=output, gqa_repeats=2, head_dim=2,
    )

    assert metrics["fp32_weight_error"] < 1e-5
    assert metrics["fp32_activation_error"] < 1e-5
    assert metrics["fp32_value_fold_error"] < 1e-5
    assert metrics["bf16_factor_weight_error"] >= metrics["fp32_weight_error"]
    assert metrics["bf16_value_fold_error"] >= metrics["fp32_value_fold_error"]
