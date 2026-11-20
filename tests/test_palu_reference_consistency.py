"""CPU tests in the isolated inference package (also runnable via PYTHONPATH)."""

import pytest
import torch

validation = pytest.importorskip("palu_vllm.validation")


def test_incompatible_reference_targets_are_detected():
    report = validation.reference_consistency(torch.tensor([[2.0]]), torch.tensor([[1.0]]))
    assert report["minimum_possible_joint_relative_error"] == pytest.approx(1 / 3)
    assert report["joint_1pct_gate_impossible"]
    assert report["finite"]


def test_identical_and_nearby_reference_targets_are_feasible():
    for scale in (1.0, 1.001):
        report = validation.reference_consistency(
            torch.tensor([[scale, scale]], dtype=torch.float64),
            torch.ones(1, 2, dtype=torch.float64),
        )
        assert not report["joint_1pct_gate_impossible"]
        assert report["minimum_possible_joint_relative_error"] == pytest.approx(
            abs(scale - 1) / (scale + 1)
        )
