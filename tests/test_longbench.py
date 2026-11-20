from __future__ import annotations

import json
from argparse import Namespace
from pathlib import Path

import pytest
import torch

from aftermath_kv.campaign.config import CampaignConfig
from aftermath_kv.campaign.engine import CampaignRunner
from aftermath_kv.campaign.longbench import LONGBENCH_TASKS, _retain_models
from aftermath_kv.cli import main
from aftermath_kv.config import ExperimentConfig
from aftermath_kv.evaluation.evaluate import _result_payload_for_task
from aftermath_kv.evaluation.longbench import apply_model_chat_template, middle_truncate_prompt

REPO_ROOT = Path(__file__).resolve().parents[1]


class Tokenizer:
    chat_template = "template"

    def __call__(self, text, **kwargs):
        del kwargs
        return Namespace(input_ids=torch.tensor([[ord(char) for char in text]]))

    def decode(self, token_ids, **kwargs):
        del kwargs
        return "".join(chr(int(token_id)) for token_id in token_ids)

    def apply_chat_template(self, messages, **kwargs):
        thinking = kwargs.get("enable_thinking")
        return f"chat:{thinking}:{messages[0]['content']}"


def test_middle_truncation_preserves_both_ends():
    tokenizer = Tokenizer()

    assert middle_truncate_prompt(tokenizer, "abcdefghij", 6) == "abchij"
    assert middle_truncate_prompt(tokenizer, "short", 6) == "short"


def test_qwen_chat_template_disables_thinking():
    prompt = apply_model_chat_template(
        Tokenizer(), "question", model_family="qwen", task_name="longbench_qasper"
    )

    assert prompt == "chat:False:question"


def test_palu_no_chat_tasks_remain_raw():
    prompt = apply_model_chat_template(
        Tokenizer(), "code", model_family="qwen", task_name="longbench_lcc"
    )

    assert prompt == "code"


def test_longbench_inventory_has_all_official_tasks():
    assert len(LONGBENCH_TASKS) == 21
    assert len(set(LONGBENCH_TASKS)) == 21
    assert all(task.startswith("longbench_") for task in LONGBENCH_TASKS)


def test_longbench_campaign_dry_run(capsys):
    main(
        [
            "campaign",
            "longbench",
            "--config",
            str(REPO_ROOT / "configs/campaigns/longbench_qwen3_32b_ratio_0_7.toml"),
            "--dry-run",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["model"] == "Qwen/Qwen3-32B"
    assert payload["target_ratio"] == 0.7
    assert payload["max_length"] == 32768
    assert payload["build_tasks"] == 4
    assert payload["evaluation_tasks"] == 105
    assert payload["tasks"] == list(LONGBENCH_TASKS)


def test_longbench_group_serialization_retains_leaf_tasks():
    results = {
        "lm_eval": {
            "longbench": {"score,none": 0.5},
            "longbench_qasper": {"score,none": 0.4},
            "hellaswag": {"acc,none": 0.3},
        },
        "compression": {"ratio": 0.7},
    }
    payload = _result_payload_for_task(results, "longbench")
    assert set(payload["lm_eval"]) == {"longbench", "longbench_qasper"}
    assert payload["compression"] == {"ratio": 0.7}


def test_external_model_retention_copies_completed_models(tmp_path):
    campaign = CampaignConfig.from_toml(
        REPO_ROOT / "configs/campaigns/longbench_qwen3_8b_ratio_0_7_palu.toml"
    )
    runner = CampaignRunner(campaign, REPO_ROOT)
    destination = tmp_path / "external"
    object.__setattr__(campaign, "retention", "external_models")
    object.__setattr__(campaign, "checkpoint_root", destination)
    method_root = tmp_path / "working" / "palu"
    model = method_root / "models" / "target_kv_ratio_0.7"
    model.mkdir(parents=True)
    (model / "config.json").write_text("{}")

    _retain_models(runner, "palu", method_root)

    retained = destination / campaign.name / "palu"
    assert (retained / "target_kv_ratio_0.7" / "config.json").is_file()
    assert (retained / "EXTERNAL_CHECKPOINT_COMPLETE").is_file()
    assert model.is_dir()


def test_method_specific_longbench_campaign_dry_run(capsys):
    main(
        [
            "campaign",
            "longbench",
            "--config",
            str(
                REPO_ROOT
                / "configs/campaigns/longbench_qwen3_8b_ratio_0_7_matryoshka_kv_keep_model.toml"
            ),
            "--dry-run",
        ]
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload["methods"] == ["matryoshka_kv"]
    assert payload["build_tasks"] == 1
    assert payload["evaluation_tasks"] == 21


@pytest.mark.parametrize("ratio", (0.6, 0.7, 0.8))
def test_qwen3_32b_matched_8k_longbench_campaign(capsys, ratio):
    ratio_id = str(ratio).replace(".", "_")
    path = REPO_ROOT / f"configs/campaigns/longbench_qwen3_32b_ratio_{ratio_id}_matched_8k.toml"
    campaign = CampaignConfig.from_toml(path)
    experiment = ExperimentConfig.from_toml(campaign.model("primary").config_path)
    assert campaign.validation.target_ratios == (ratio,)
    assert campaign.retention == "external_models"
    assert experiment.model.model_id == "Qwen/Qwen3-32B"
    assert experiment.calibration.num_samples == 256
    assert experiment.calibration.sequence_length == 1024
    assert experiment.update is not None
    assert (experiment.update.dataset, experiment.update.num_samples,
            experiment.update.sequence_length, experiment.seed + experiment.update.seed_offset) == (
                "wikitext2", 64, 8192, 10002
            )

    main(["campaign", "longbench", "--config", str(path), "--dry-run"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["target_ratio"] == ratio
    assert payload["methods"] == ["palu", "palu_decoder_refined", "recalkv"]
    assert payload["build_tasks"] == 3
    assert payload["evaluation_tasks"] == 63


@pytest.mark.parametrize(
    ("gpu", "methods", "build_tasks"),
    (
        (0, ["baseline", "palu"], 1),
        (1, ["recalkv", "palu_decoder_refined"], 2),
    ),
)
def test_phi4_14b_longbench_campaign_dry_run(capsys, gpu, methods, build_tasks):
    path = REPO_ROOT / f"configs/campaigns/longbench_phi4_14b_ratio_0_7_fixed_rope_gpu{gpu}.toml"
    campaign = CampaignConfig.from_toml(path)
    experiment = ExperimentConfig.from_toml(campaign.model("primary").config_path)
    assert campaign.validation.target_ratios == (0.7,)
    assert campaign.refinement.steps == 64
    assert campaign.refinement.learning_rate == 1e-5
    assert campaign.refinement.batch_size == 4
    assert experiment.model.model_id == "microsoft/phi-4"
    assert experiment.update is not None
    assert experiment.update.sequence_length == 2048

    main(["campaign", "longbench", "--config", str(path), "--dry-run"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["methods"] == methods
    assert payload["calibration_seed"] == 2
    assert payload["target_ratio"] == 0.7
    assert payload["max_length"] == 14336
    assert payload["head_group_size"] == 5
    assert payload["build_tasks"] == build_tasks
    assert payload["evaluation_tasks"] == 42
