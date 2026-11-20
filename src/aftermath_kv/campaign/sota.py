"""Matched-budget AfterMath/MatryoshkaKV/ReCalKV comparison campaign."""

from __future__ import annotations

from aftermath_kv.campaign.overview import run_method_overview

SOTA_METHODS = (
    ("palu_plus_plus", "palu", "unused", "activation_svd", 0.0, True),
    ("matryoshka_kv", "matryoshka_kv", "unused", "activation_svd", 1e-4, False),
    ("recalkv", "recalkv", "unused", "covariance_weighted", 0.0, False),
)

SOTA_METHOD_BY_ID = {row[1]: row for row in SOTA_METHODS}


def run_sota_comparison(
    runner, *, dry_run=False, resume_after_code_change=False, method: str | None = None
) -> None:
    """Run the three-method comparison using the overview campaign machinery."""
    methods = SOTA_METHODS if method is None else (SOTA_METHOD_BY_ID[method],)
    run_method_overview(
        runner,
        dry_run=dry_run,
        resume_after_code_change=resume_after_code_change,
        methods=methods,
        include_baseline=method is None,
    )
