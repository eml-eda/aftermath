from types import SimpleNamespace

import pytest
import torch
from lm_eval.models.huggingface import HFLM

from aftermath_kv.evaluation.evaluate import setup_parser
from aftermath_kv.evaluation.numerics import (
    FiniteCheckingHFLM,
    NonFiniteLogitsError,
    ensure_finite_tensor,
    evaluation_dtype,
)


@pytest.mark.parametrize("requested,expected", [
    (None, torch.float16), ("float16", torch.float16),
    ("bfloat16", torch.bfloat16), ("float32", torch.float32),
])
def test_dtype_override_and_legacy_defaults(requested, expected):
    assert evaluation_dtype(SimpleNamespace(model_type="qwen3"), requested) == expected
    assert evaluation_dtype(SimpleNamespace(model_type="phi3")) == torch.bfloat16


def test_cli_accepts_explicit_bfloat16():
    args = setup_parser().parse_args(["--model_path", "local", "--dtype", "bfloat16"])
    assert args.dtype == "bfloat16"


def test_invalid_dtype_rejected():
    with pytest.raises(ValueError):
        evaluation_dtype(SimpleNamespace(model_type="qwen3"), "int8")


@pytest.mark.parametrize("invalid", [float("nan"), float("inf")])
def test_ppl_finite_check(invalid):
    with pytest.raises(NonFiniteLogitsError):
        ensure_finite_tensor(torch.tensor([invalid]), "PPL")
    ensure_finite_tensor(torch.ones(3), "PPL")


def test_rolling_likelihood_finite_check(monkeypatch):
    monkeypatch.setattr(HFLM, "loglikelihood_rolling", lambda *args, **kwargs: [float("nan")])
    model = FiniteCheckingHFLM.__new__(FiniteCheckingHFLM)
    model.reset_checks()
    with pytest.raises(NonFiniteLogitsError):
        model.loglikelihood_rolling([])
