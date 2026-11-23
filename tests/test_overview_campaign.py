from __future__ import annotations

import json
from pathlib import Path

from aftermath_kv.campaign.config import CampaignConfig
from aftermath_kv.campaign.engine import CampaignRunner
from aftermath_kv.cli import main
from aftermath_kv.config import ExperimentConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = (
    (REPO_ROOT / "configs/campaigns/method_overview_qwen3_8b.toml", "qwen3_8b"),
    (REPO_ROOT / "configs/campaigns/method_overview_llama3_8b.toml", "llama3_8b"),
    (REPO_ROOT / "configs/campaigns/method_overview_qwen3_32b.toml", "qwen3_32b"),
)


def test_overview_dry_runs_describe_complete_matrix(capsys):
    for config, expected_model in CONFIGS:
        main(["campaign", "overview", "--config", str(config), "--dry-run"])
        description = json.loads(capsys.readouterr().out)
        assert description["model"] == expected_model
        assert description["methods"] == [
            "mlp_qr", "direct_qr", "palu", "aftermath",
        ]
        assert description["target_ratios"] == [0.9, 0.8, 0.7, 0.6]
        assert description["pipeline_tasks"] == 13
        assert description["expected_result_rows"] == 49


def test_overview_generated_configs_encode_the_four_methods(tmp_path):
    campaign = CampaignConfig.from_toml(CONFIGS[0][0])
    runner = CampaignRunner(campaign, REPO_ROOT)
    object.__setattr__(runner, "root", tmp_path)
    experiment = ExperimentConfig.from_toml(REPO_ROOT / "configs/models/qwen3-8b.toml")

    common = dict(
        experiment=experiment,
        loss="layer_normalized",
        ratios=(0.9, 0.8, 0.7, 0.6),
        ranks=(1024, 920, 816, 712, 608, 512),
        seed=1,
        samples=128,
        sequence_length=1024,
        evaluation_tasks=("hellaswag", "mmlu", "wikitext2", "c4"),
    )
    mlp = runner._generated_config(
        **common, name="mlp", method="learned_qr", parameterization="mlp_qr",
        initialization="random_orthogonal", learning_rate=0.005,
    ).read_text()
    direct = runner._generated_config(
        **common, name="direct", method="learned_qr", parameterization="direct_qr",
        initialization="activation_svd", learning_rate=0.005,
    ).read_text()
    palu = runner._generated_config(
        **common, name="palu", method="palu", parameterization="unused",
        initialization="activation_svd", learning_rate=0.0, group_size=4,
        palu_search="fisher_uniform", palu_decoder_finetune=False,
    ).read_text()
    refined = runner._generated_config(
        **common, name="refined", method="palu", parameterization="unused",
        initialization="activation_svd", learning_rate=0.0, group_size=4,
        palu_search="fisher_uniform", palu_decoder_finetune=True,
    ).read_text()

    assert 'parameterization = "mlp_qr"' in mlp
    assert 'initialization = "random_orthogonal"' in mlp
    assert 'parameterization = "direct_qr"' in direct
    assert 'initialization = "activation_svd"' in direct
    assert 'search = "fisher_uniform"' in palu
    assert "decoder_finetune = false" in palu
    assert "decoder_finetune = true" in refined
    assert "finetune_steps = 50" in refined
    for payload in (mlp, direct, palu, refined):
        assert "target_kv_ratios = [0.9, 0.8, 0.7, 0.6]" in payload
        assert 'tasks = ["hellaswag", "mmlu", "wikitext2", "c4"]' in payload


def test_llama_overview_uses_validated_refinement_settings():
    llama = CampaignConfig.from_toml(CONFIGS[1][0])
    assert llama.name == "method-overview-llama3-8b-v2"
    assert llama.refinement.learning_rate == 1e-5
    assert llama.refinement.batch_size == 4
    assert llama.refinement.steps == 64


def test_default_refinement_does_not_change_legacy_campaign_hash_payload():
    qwen = CampaignConfig.from_toml(CONFIGS[0][0])
    assert qwen.refinement.learning_rate == 3e-4
    assert "refinement" not in qwen.to_dict()
