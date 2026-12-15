from __future__ import annotations

import tomllib
from pathlib import Path

from aftermath_kv.campaign.config import CampaignConfig
from aftermath_kv.campaign.engine import CampaignRunner

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIG = REPO_ROOT / "configs/campaigns/palu_refinement_length_qwen3_8b.toml"


def test_generated_config_overrides_only_update_shape(tmp_path):
    campaign = CampaignConfig.from_toml(CONFIG)
    runner = CampaignRunner(campaign, REPO_ROOT)
    object.__setattr__(runner, "root", tmp_path)
    experiment = runner._experiment("primary")
    generated = runner._generated_config(
        experiment,
        name="length-test",
        method="palu",
        parameterization="unused",
        initialization="activation_svd",
        learning_rate=0.0,
        loss="layer_normalized",
        ratios=(0.7,),
        ranks=campaign.validation.candidate_ranks,
        seed=2,
        samples=experiment.calibration.num_samples,
        sequence_length=experiment.calibration.sequence_length,
        group_size=4,
        evaluation_tasks=("mmlu", "wikitext2"),
        palu_decoder_finetune=True,
        update_samples=64,
        update_sequence_length=8192,
    )
    with generated.open("rb") as handle:
        values = tomllib.load(handle)
    assert values["calibration"] == {
        "dataset": "wikitext2",
        "num_samples": 256,
        "sequence_length": 1024,
    }
    assert values["update"]["num_samples"] == 64
    assert values["update"]["sequence_length"] == 8192
    assert values["evaluation"]["tasks"] == ["mmlu", "wikitext2"]
    assert values["method"]["palu"]["decoder_finetune"] is True
