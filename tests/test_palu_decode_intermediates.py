"""CPU checks for diagnostic metrics; GPU capture tests live with the kernel."""

import pytest
import torch

pytest.importorskip("palu_vllm")

from palu_vllm.decode_intermediates import tensor_error


def test_diagnostic_metrics_do_not_broadcast():
    value = torch.tensor([[0.0, 2.0]])
    assert tensor_error(value, value) == {
        "relative_l2": 0.0,
        "maximum_absolute_error": 0.0,
        "exact_fraction": 1.0,
        "finite": True,
    }
    with pytest.raises(ValueError, match="identical shapes"):
        tensor_error(value, value[0])


def test_diagnostic_metrics_detect_nonfinite_and_zeros():
    value = torch.zeros(2)
    assert tensor_error(value, value)["relative_l2"] == 0
    assert not tensor_error(torch.tensor([float("nan"), 0]), value)["finite"]
