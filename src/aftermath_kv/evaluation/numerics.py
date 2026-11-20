"""Fail closed on invalid evaluation numerics; precision is a recorded choice."""

from __future__ import annotations

import json
import math

import torch
from lm_eval.models.huggingface import HFLM


class NonFiniteLogitsError(RuntimeError):
    """Non-finite model outputs must never become benchmark scores."""


def ensure_finite_tensor(value: torch.Tensor, label: str) -> None:
    if not torch.isfinite(value).all():
        raise NonFiniteLogitsError(f"Non-finite {label} (dtype={value.dtype}, shape={tuple(value.shape)})")


def evaluation_dtype(config, requested: str | None = None) -> torch.dtype:
    """Honor explicit precision without silently changing existing experiment cohorts."""
    if requested is None:
        return torch.bfloat16 if config.model_type == "phi3" else torch.float16
    choices = {"float16": torch.float16, "bfloat16": torch.bfloat16, "float32": torch.float32}
    if requested not in choices:
        raise ValueError(f"Unsupported evaluation dtype: {requested}")
    return choices[requested]


class FiniteCheckingHFLM(HFLM):
    def __init__(self, *args, **kwargs):
        self.reset_checks()
        super().__init__(*args, **kwargs)

    def reset_checks(self) -> None:
        self.checked_forward_calls = 0
        self.first_invalid_output = None
        self.first_invalid_likelihood = None

    def _model_call(self, *args, **kwargs):
        logits = super()._model_call(*args, **kwargs)
        self.checked_forward_calls += 1
        if not torch.isfinite(logits).all():
            self.first_invalid_output = {
                "forward_call": self.checked_forward_calls, "shape": list(logits.shape),
                "dtype": str(logits.dtype),
                "nan_count": int(torch.isnan(logits).sum().item()),
                "inf_count": int(torch.isinf(logits).sum().item()),
            }
            raise NonFiniteLogitsError(json.dumps(self.first_invalid_output))
        return logits

    def loglikelihood(self, *args, **kwargs):
        results = super().loglikelihood(*args, **kwargs)
        for index, (score, _) in enumerate(results):
            if not math.isfinite(score):
                self.first_invalid_likelihood = {
                    "request_index": index, "is_nan": math.isnan(score), "is_inf": math.isinf(score),
                }
                raise NonFiniteLogitsError(json.dumps(self.first_invalid_likelihood))
        return results

    def loglikelihood_rolling(self, *args, **kwargs):
        results = super().loglikelihood_rolling(*args, **kwargs)
        if any(not math.isfinite(score) for score in results):
            raise NonFiniteLogitsError("Non-finite rolling loglikelihood")
        return results
