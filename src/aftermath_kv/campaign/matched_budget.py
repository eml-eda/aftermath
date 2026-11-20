"""ReCalKV-budget matched Qwen3-8B comparison partitions."""

from __future__ import annotations

from aftermath_kv.campaign.overview import EIGEN_METHOD, OVERVIEW_METHODS, run_method_overview
from aftermath_kv.campaign.sota import SOTA_METHOD_BY_ID

_EIGEN = EIGEN_METHOD
_MLP_QR = next(row for row in OVERVIEW_METHODS if row[0] == "mlp_qr")
_DIRECT_QR = next(row for row in OVERVIEW_METHODS if row[0] == "direct_qr")
_PALU = next(row for row in OVERVIEW_METHODS if row[0] == "palu")
_PALU_PLUS_PLUS = next(row for row in OVERVIEW_METHODS if row[0] == "palu_decoder_refined")
PARTITIONS = {
    "baseline_eigen": ((_EIGEN,), True),
    "stief_pair": ((_MLP_QR, _DIRECT_QR), False),
    "all": (
        (_PALU, _PALU_PLUS_PLUS, SOTA_METHOD_BY_ID["matryoshka_kv"], SOTA_METHOD_BY_ID["recalkv"]),
        True,
    ),
    "palu_pair": ((_PALU, _PALU_PLUS_PLUS), True),
    "palu_pair_no_baseline": ((_PALU, _PALU_PLUS_PLUS), False),
    "sota_pair": (
        (SOTA_METHOD_BY_ID["matryoshka_kv"], SOTA_METHOD_BY_ID["recalkv"]),
        False,
    ),
    "baseline_palu": ((_PALU,), True),
    "recalkv": ((SOTA_METHOD_BY_ID["recalkv"],), False),
    "matryoshka_kv": ((SOTA_METHOD_BY_ID["matryoshka_kv"],), False),
    "palu_plus_plus": ((_PALU_PLUS_PLUS,), False),
}


def run_matched_budget(
    runner,
    *,
    partition: str,
    dry_run: bool = False,
    resume_after_code_change: bool = False,
) -> None:
    """Run one independently resumable GPU partition of the matched-budget study."""
    methods, include_baseline = PARTITIONS[partition]
    run_method_overview(
        runner,
        dry_run=dry_run,
        resume_after_code_change=resume_after_code_change,
        methods=methods,
        include_baseline=include_baseline,
    )
