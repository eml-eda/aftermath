from __future__ import annotations

import json
from pathlib import Path

from aftermath_kv.campaign.config import CampaignConfig
from aftermath_kv.campaign.engine import CampaignRunner
from aftermath_kv.campaign.focused import _result_rows, _select_direct_configuration
from aftermath_kv.cli import main
from aftermath_kv.config import ExperimentConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
FOCUSED_CONFIG = REPO_ROOT / "configs/campaigns/direct_qr_palu_b200.toml"


def test_focused_dry_run_describes_bounded_matrix(capsys):
    main(["campaign", "compare", "--config", str(FOCUSED_CONFIG), "--dry-run"])

    description = json.loads(capsys.readouterr().out)
    assert description["direct_qr_tuning_tasks"] == 180
    assert description["comparison_methods"] == ["baseline", "mlp_qr", "direct_qr", "palu"]


def test_direct_configuration_requires_full_cells_and_uses_mean_loss():
    metrics = [
        {
            "initialization": initialization,
            "learning_rate": learning_rate,
            "best_loss": loss,
            "condition_number": 1.0,
            "elapsed_seconds": 2.0,
        }
        for initialization, learning_rate, losses in (
            ("random_orthogonal", 1e-3, (0.3, 0.4)),
            ("activation_svd", 3e-3, (0.2, 0.25)),
        )
        for loss in losses
    ]

    decision = _select_direct_configuration(metrics)

    assert decision["initialization"] == "activation_svd"
    assert decision["learning_rate"] == 3e-3
    assert decision["required_coverage"] == 2


def test_generated_baseline_and_palu_configs_are_method_specific(tmp_path):
    campaign = CampaignConfig.from_toml(FOCUSED_CONFIG)
    runner = CampaignRunner(campaign, REPO_ROOT)
    object.__setattr__(runner, "root", tmp_path)
    experiment = ExperimentConfig.from_toml(REPO_ROOT / "configs/models/qwen3-8b.toml")
    common = {
        "experiment": experiment,
        "parameterization": "unused",
        "initialization": "random_orthogonal",
        "learning_rate": 0.0,
        "loss": "layer_normalized",
        "ratios": (0.9,),
        "ranks": (1024, 920),
        "seed": 2,
        "samples": 8,
        "sequence_length": 128,
    }
    baseline = runner._generated_config(name="baseline", method="baseline", **common).read_text()
    palu = runner._generated_config(name="palu", method="palu", group_size=4, **common).read_text()

    assert "[method.palu]" not in baseline
    assert "[method.learned_qr]" not in baseline
    assert "[method.palu]" in palu
    assert "head_group_size = 4" in palu


def test_result_rows_report_achieved_ratio(tmp_path):
    result = tmp_path / "experiments/run/learned_qr/results/target_kv_ratio_0.8"
    result.mkdir(parents=True)
    for dataset, payload in {
        "wikitext2": {"ppl": {"wikitext2": 10.0}},
        "c4": {"ppl": {"c4": 14.0}},
        "hellaswag": {"lm_eval": {"hellaswag": {"acc,none": 0.5}}},
        "mmlu": {"lm_eval": {"mmlu": {"acc,none": 0.6}}},
    }.items():
        payload["compression"] = {"ratio": 0.797}
        (result / f"results_{dataset}.json").write_text(json.dumps(payload))

    rows = _result_rows(tmp_path, "run", "learned_qr", 3)

    assert rows == [
        {
            "method": "run",
            "seed": 3,
            "requested_ratio": 0.8,
            "achieved_ratio": 0.797,
            "wikitext2": 10.0,
            "c4": 14.0,
            "hellaswag": 0.5,
            "mmlu": 0.6,
        }
    ]
