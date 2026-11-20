"""CPU checks for raw-key arithmetic diagnostic metrics."""

import pytest
import torch

pytest.importorskip("palu_vllm")

from palu_vllm.reconstruction_probe import comparison


def test_reconstruction_metrics_count_half_ulp_differences():
    expected = torch.ones(2, 3, dtype=torch.float16)
    actual = expected.clone()
    actual[0, 0] = torch.nextafter(actual[0, 0], torch.tensor(2.0).half())
    report = comparison(actual, expected)
    assert report["different_elements"] == 1
    assert report["elements"] == 6
    assert report["maximum_absolute_error"] == 2**-10
    assert report["relative_l2"] == pytest.approx(2**-10 / 6**0.5)
    assert report["finite"]


def test_reconstruction_metrics_do_not_hide_nonfinite_values():
    report = comparison(torch.tensor([float("inf")]), torch.ones(1))
    assert not report["finite"]
    assert report["different_elements"] == 1
