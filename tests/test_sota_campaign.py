import json
from pathlib import Path

from aftermath_kv.campaign import CampaignConfig, CampaignRunner
from aftermath_kv.cli import main
from aftermath_kv.config import ExperimentConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
CONFIGS = (
    REPO_ROOT / "configs/campaigns/sota_qwen3_8b.toml",
    REPO_ROOT / "configs/campaigns/sota_llama3_8b.toml",
    REPO_ROOT / "configs/campaigns/sota_qwen3_32b.toml",
)


def test_sota_campaign_matrices_are_complete(capsys) -> None:
    for path in CONFIGS:
        main(["campaign", "sota", "--config", str(path), "--dry-run"])
        payload = json.loads(capsys.readouterr().out)
        assert payload["methods"] == ["aftermath", "matryoshka_kv", "recalkv"]
        assert payload["target_ratios"] == [0.9, 0.8, 0.7, 0.6]
        expected_seeds = 1 if "32b" in path.name else 3
        assert payload["pipeline_tasks"] == expected_seeds * 3 + 1
        assert payload["expected_result_rows"] == expected_seeds * 3 * 4 + 1


def test_generated_configs_encode_new_method_options(tmp_path) -> None:
    campaign = CampaignConfig.from_toml(CONFIGS[0])
    runner = CampaignRunner(campaign, REPO_ROOT)
    object.__setattr__(runner, "root", tmp_path)
    experiment = ExperimentConfig.from_toml(REPO_ROOT / "configs/models/qwen3-8b.toml")
    common = dict(
        experiment=experiment,
        parameterization="unused",
        initialization="activation_svd",
        learning_rate=1e-4,
        loss="layer_normalized",
        ratios=(0.9, 0.8, 0.7, 0.6),
        ranks=(1024, 920, 816, 712),
        seed=2,
        samples=128,
        sequence_length=1024,
    )
    matryoshka = runner._generated_config(
        name="matryoshka", method="matryoshka_kv", **common
    )
    recalkv = runner._generated_config(
        name="recalkv", method="recalkv", group_size=4, **common
    )
    matryoshka_config = ExperimentConfig.from_toml(matryoshka)
    recalkv_config = ExperimentConfig.from_toml(recalkv)
    assert matryoshka_config.options_for("matryoshka_kv")["steps"] == 128
    assert matryoshka_config.options_for("matryoshka_kv")["rank_levels"] == 8
    assert recalkv_config.options_for("recalkv")["head_group_size"] == 4
    assert recalkv_config.options_for("recalkv")["ovc_iterations"] == 1
