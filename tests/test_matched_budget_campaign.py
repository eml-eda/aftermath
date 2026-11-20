from __future__ import annotations

import json
from pathlib import Path

import pytest

from aftermath_kv.campaign.config import CampaignConfig
from aftermath_kv.campaign.engine import CampaignRunner
from aftermath_kv.cli import main
from aftermath_kv.config import ExperimentConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
PARTITIONS = {
    "baseline_palu": ("palu", 4, 13),
    "recalkv": ("recalkv", 3, 12),
    "matryoshka_kv": ("matryoshka_kv", 3, 12),
    "palu_plus_plus": ("palu_decoder_refined", 3, 12),
}


MULTI_MODEL_PARTITIONS = (
    (
        "recalkv_budget_llama3_8b_all.toml",
        "all",
        ["palu", "palu_decoder_refined", "matryoshka_kv", "recalkv"],
        13,
        49,
    ),
    (
        "recalkv_budget_qwen3_14b_palu_pair.toml",
        "palu_pair",
        ["palu", "palu_decoder_refined"],
        7,
        25,
    ),
    ("recalkv_budget_qwen3_14b_sota_pair.toml", "sota_pair", ["matryoshka_kv", "recalkv"], 6, 24),
    (
        "recalkv_budget_qwen3_32b_palu_pair.toml",
        "palu_pair",
        ["palu", "palu_decoder_refined"],
        7,
        25,
    ),
    ("recalkv_budget_qwen3_32b_sota_pair.toml", "sota_pair", ["matryoshka_kv", "recalkv"], 6, 24),
)


@pytest.mark.parametrize("partition,expected", PARTITIONS.items())
def test_matched_budget_partition_dry_run(capsys, partition, expected):
    method, tasks, rows = expected
    config = REPO_ROOT / f"configs/campaigns/recalkv_budget_qwen3_8b_{partition}.toml"
    main(
        [
            "campaign",
            "matched",
            "--config",
            str(config),
            "--matched-partition",
            partition,
            "--dry-run",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["methods"] == [method]
    assert payload["pipeline_tasks"] == tasks
    assert payload["expected_result_rows"] == rows


def test_generated_config_contains_both_data_budgets(tmp_path):
    campaign_path = REPO_ROOT / "configs/campaigns/recalkv_budget_qwen3_8b_recalkv.toml"
    runner = CampaignRunner(CampaignConfig.from_toml(campaign_path), REPO_ROOT)
    object.__setattr__(runner, "root", tmp_path)
    experiment = ExperimentConfig.from_toml(REPO_ROOT / "configs/qwen3-8b-recalkv-budget.toml")
    payload = runner._generated_config(
        experiment,
        name="recalkv",
        method="recalkv",
        parameterization="unused",
        initialization="covariance_weighted",
        learning_rate=0.0,
        loss="layer_normalized",
        ratios=(0.9, 0.8, 0.7, 0.6),
        ranks=(128, 96),
        seed=3,
        samples=256,
        sequence_length=1024,
        group_size=4,
    ).read_text()
    assert "[calibration]" in payload
    assert "num_samples = 256" in payload
    assert "sequence_length = 1024" in payload
    assert "[update]" in payload
    assert "sequence_length = 2048" in payload
    assert "seed_offset = 10000" in payload


@pytest.mark.parametrize("filename,partition,methods,tasks,rows", MULTI_MODEL_PARTITIONS)
def test_multi_model_matched_budget_dry_runs(capsys, filename, partition, methods, tasks, rows):
    main(
        [
            "campaign",
            "matched",
            "--config",
            str(REPO_ROOT / "configs/campaigns" / filename),
            "--matched-partition",
            partition,
            "--dry-run",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["methods"] == methods
    assert payload["pipeline_tasks"] == tasks
    assert payload["expected_result_rows"] == rows


@pytest.mark.parametrize(
    "experiment_path,expected",
    (
        ("configs/qwen3-14b-recalkv-budget.toml", False),
        ("configs/qwen3-32b-recalkv-budget.toml", True),
    ),
)
def test_matryoshka_checkpointing_is_enabled_only_for_32b(tmp_path, experiment_path, expected):
    campaign_path = REPO_ROOT / "configs/campaigns/recalkv_budget_qwen3_32b_sota_pair.toml"
    runner = CampaignRunner(CampaignConfig.from_toml(campaign_path), REPO_ROOT)
    object.__setattr__(runner, "root", tmp_path)
    experiment = ExperimentConfig.from_toml(REPO_ROOT / experiment_path)
    payload = runner._generated_config(
        experiment,
        name="matryoshka_kv",
        method="matryoshka_kv",
        parameterization="unused",
        initialization="activation_svd",
        learning_rate=1e-4,
        loss="layer_normalized",
        ratios=(0.9, 0.8, 0.7, 0.6),
        ranks=(128, 96),
        seed=1,
        samples=256,
        sequence_length=1024,
        group_size=4,
    ).read_text()
    assert ("gradient_checkpointing = true" in payload) is expected




def test_phi4_generated_configs_preserve_bfloat16_and_group_size(tmp_path):
    campaign_path = REPO_ROOT / "configs/campaigns/phi4_14b_postfix_short_palu_pair.toml"
    runner = CampaignRunner(CampaignConfig.from_toml(campaign_path), REPO_ROOT)
    object.__setattr__(runner, "root", tmp_path)
    experiment = ExperimentConfig.from_toml(REPO_ROOT / "configs/phi4-14b-recalkv-budget.toml")
    payload = runner._generated_config(
        experiment, name="palu", method="palu", parameterization="unused",
        initialization="activation_svd", learning_rate=0.0, loss="layer_normalized",
        ratios=(0.9, 0.8, 0.7, 0.6), ranks=(1280, 1020, 770), seed=1,
        samples=256, sequence_length=1024, group_size=5,
    ).read_text()
    assert 'family = "phi3"' in payload
    assert 'dtype = "bfloat16"' in payload
    assert "head_group_size = 5" in payload
