import pytest
import torch
from lm_eval.models.huggingface import HFLM

from aftermath_kv.research.eval_precision_diagnostic import (
    FiniteCheckingHFLM,
    NonFiniteLogitsError,
)


def test_finite_checker_returns_unchanged_logits(monkeypatch):
    logits = torch.randn(1, 3, 8)
    monkeypatch.setattr(HFLM, "_model_call", lambda *args, **kwargs: logits)
    model = FiniteCheckingHFLM.__new__(FiniteCheckingHFLM)
    model.reset_checks()
    assert model._model_call(torch.ones(1, 3)) is logits
    assert model.checked_forward_calls == 1
    assert model.first_invalid_output is None


@pytest.mark.parametrize("invalid", [float("nan"), float("inf"), -float("inf")])
def test_finite_checker_prevents_invalid_likelihoods_from_becoming_accuracy(monkeypatch, invalid):
    logits = torch.zeros(1, 3, 8)
    logits[0, 1, 0] = invalid
    monkeypatch.setattr(HFLM, "_model_call", lambda *args, **kwargs: logits)
    model = FiniteCheckingHFLM.__new__(FiniteCheckingHFLM)
    model.reset_checks()
    with pytest.raises(NonFiniteLogitsError):
        model._model_call(torch.ones(1, 3))
    assert model.first_invalid_output["nan_count"] + model.first_invalid_output["inf_count"] == 1


def test_finite_checker_rejects_invalid_likelihood_even_if_logits_were_finite(monkeypatch):
    monkeypatch.setattr(HFLM, "loglikelihood", lambda *args, **kwargs: [(float("nan"), False)])
    model = FiniteCheckingHFLM.__new__(FiniteCheckingHFLM)
    model.reset_checks()
    with pytest.raises(NonFiniteLogitsError):
        model.loglikelihood([])
    assert model.first_invalid_output is None
    assert model.first_invalid_likelihood == {"request_index": 0, "is_nan": True, "is_inf": False}
