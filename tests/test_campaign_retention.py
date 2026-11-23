from __future__ import annotations

import json
from pathlib import Path

import pytest

from aftermath_kv.campaign.config import CampaignConfig
from aftermath_kv.campaign.decisions import screening_training_metrics
from aftermath_kv.campaign.engine import CampaignRunner, FatalCampaignError
from aftermath_kv.campaign.state import CampaignState
from aftermath_kv.campaign.tasks import (
    command_task,
    local_training_task,
    score_task,
    screening_tasks,
)
from aftermath_kv.config import ExperimentConfig

REPO_ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_CONFIG = REPO_ROOT / "configs/campaigns/learned_qr_simplification_b200.toml"


def test_campaign_local_training_does_not_checkpoint(tmp_path):
    campaign = CampaignConfig.from_toml(CAMPAIGN_CONFIG)
    experiment = ExperimentConfig.from_toml(REPO_ROOT / "configs/models/qwen3-8b.toml")
    task = local_training_task(
        REPO_ROOT,
        experiment,
        tmp_path,
        stage="test",
        label="direct_qr",
        layer=0,
        rank=32,
        seed=1,
        samples=1,
        sequence_length=16,
        max_steps=1,
    )

    assert campaign.retention == "results_only"
    assert campaign.checkpoint_root is None
    assert "--checkpoint_dir" not in task.command

    runner = CampaignRunner(campaign, REPO_ROOT)
    quant_task = runner._quantization_tasks(
        "trial", experiment, (0.9,), stage="quant", dependency="pipeline"
    )[0]
    revision_index = quant_task.command.index("--revision")
    assert quant_task.command[revision_index + 1] == experiment.model.revision


def test_results_only_pruning_keeps_metrics_and_results(tmp_path):
    campaign = CampaignConfig.from_toml(CAMPAIGN_CONFIG)
    runner = CampaignRunner(campaign, REPO_ROOT)
    object.__setattr__(runner, "root", tmp_path)
    experiment = ExperimentConfig.from_toml(REPO_ROOT / "configs/models/qwen3-8b.toml")
    task = local_training_task(
        REPO_ROOT,
        experiment,
        tmp_path,
        stage="test",
        label="direct_qr",
        layer=0,
        rank=32,
        seed=1,
        samples=1,
        sequence_length=16,
        max_steps=1,
    )
    (task.output_dir / "bases").mkdir(parents=True)
    (task.output_dir / "metrics.jsonl").write_text("{}\n")
    runner._prune_local_artifacts(task, "succeeded")
    assert not (task.output_dir / "bases").exists()
    assert (task.output_dir / "metrics.jsonl").is_file()

    method_root = tmp_path / "experiments" / "trial" / "learned_qr"
    for name in ("models", "state", "results"):
        (method_root / name).mkdir(parents=True)
        (method_root / name / "marker").write_text(name)
    runner._prune_experiment_artifacts("trial")
    assert not (method_root / "models").exists()
    assert not (method_root / "state").exists()
    assert (method_root / "results" / "marker").is_file()


def test_screening_basis_is_pruned_only_after_scoring(tmp_path):
    campaign = CampaignConfig.from_toml(CAMPAIGN_CONFIG)
    runner = CampaignRunner(campaign, REPO_ROOT)
    experiment = ExperimentConfig.from_toml(REPO_ROOT / "configs/models/qwen3-8b.toml")
    fit = local_training_task(
        REPO_ROOT,
        experiment,
        tmp_path,
        stage="screening",
        label="direct_qr",
        layer=0,
        rank=32,
        seed=1,
        samples=1,
        sequence_length=16,
        max_steps=1,
        defer_cleanup_until_score=True,
    )
    score = score_task(
        REPO_ROOT,
        experiment,
        fit,
        samples=1,
        sequence_length=16,
        layer=0,
        rank=32,
        seed=1,
    )
    bases = fit.output_dir / "bases"
    bases.mkdir(parents=True)

    runner._prune_local_artifacts(fit, "succeeded")
    assert bases.is_dir()
    runner._prune_local_artifacts(score, "failed_recoverable")
    assert bases.is_dir()
    runner._prune_local_artifacts(score, "succeeded")
    assert not bases.exists()


def test_screening_declares_adjacent_fit_score_pairs(tmp_path):
    experiment = ExperimentConfig.from_toml(REPO_ROOT / "configs/models/qwen3-8b.toml")
    tasks = screening_tasks(
        REPO_ROOT,
        experiment,
        tmp_path,
        layers=(0,),
        ranks=(32, 16),
        variants=("direct_qr",),
        representative_layer=0,
        representative_rank=32,
        seeds=(2,),
        samples=1,
        sequence_length=16,
        max_steps=1,
    )

    assert [task.metadata["kind"] for task in tasks] == [
        "local_training",
        "local_score",
        "local_training",
        "local_score",
    ]
    assert tasks[0].output_dir == tasks[1].output_dir
    assert tasks[2].output_dir == tasks[3].output_dir


def test_pipeline_artifacts_are_pruned_only_after_consumers_succeed(tmp_path):
    campaign = CampaignConfig.from_toml(CAMPAIGN_CONFIG)
    runner = CampaignRunner(campaign, REPO_ROOT)
    object.__setattr__(runner, "root", tmp_path)
    task = command_task(
        name="consumer",
        stage="consumer",
        command=("true",),
        repo_root=tmp_path,
        output_dir=tmp_path / "consumer",
    )
    state = CampaignState(tmp_path / "campaign.sqlite3")
    method_root = tmp_path / "experiments" / "trial" / "learned_qr"
    for name in ("models", "state", "results"):
        (method_root / name).mkdir(parents=True)
    try:
        state.register_task(task)
        with pytest.raises(FatalCampaignError):
            runner._prune_experiment_after(state, (task,), "consumer", "trial")
        assert (method_root / "models").is_dir()
        assert (method_root / "state").is_dir()

        state.claim(task.task_id)
        state.finish(task.task_id, "succeeded")
        runner._prune_experiment_after(state, (task,), "consumer", "trial")
        assert not (method_root / "models").exists()
        assert not (method_root / "state").exists()
        assert (method_root / "results").is_dir()
    finally:
        state.close()


def test_screening_metrics_require_successful_score(tmp_path):
    experiment = ExperimentConfig.from_toml(REPO_ROOT / "configs/models/qwen3-8b.toml")
    fit = local_training_task(
        REPO_ROOT,
        experiment,
        tmp_path,
        stage="screening",
        label="direct_qr",
        layer=0,
        rank=32,
        seed=1,
        samples=1,
        sequence_length=16,
        max_steps=1,
        defer_cleanup_until_score=True,
    )
    score = score_task(
        REPO_ROOT, experiment, fit, samples=1, sequence_length=16, layer=0, rank=32, seed=1
    )
    metrics_path = fit.output_dir / "metrics.jsonl"
    metrics_path.parent.mkdir(parents=True)
    metrics_path.write_text(
        json.dumps(
            {
                "event": "training_complete",
                "best_loss": 0.25,
                "condition_number": 1.0,
            }
        )
        + "\n"
    )
    state = CampaignState(tmp_path / "campaign.sqlite3")
    try:
        state.register_task(fit)
        state.register_task(score)
        state.claim(fit.task_id)
        state.finish(fit.task_id, "succeeded")
        pending = screening_training_metrics(state.tasks(stage="screening"))
        assert pending[0]["best_loss"] == float("inf")

        state.claim(score.task_id)
        state.finish(score.task_id, "succeeded")
        completed = screening_training_metrics(state.tasks(stage="screening"))
        assert completed[0]["best_loss"] == 0.25
    finally:
        state.close()


def test_head_grouping_decision_requires_and_uses_complete_results(tmp_path):
    campaign = CampaignConfig.from_toml(CAMPAIGN_CONFIG)
    runner = CampaignRunner(campaign, REPO_ROOT)
    object.__setattr__(runner, "root", tmp_path)
    for group_size, base in ((1, 8.0), (2, 10.0)):
        result_dir = (
            tmp_path
            / "experiments"
            / f"qwen3_8b-learned_qr-value_group_{group_size}"
            / "learned_qr"
            / "results"
            / "target_kv_ratio_0.8"
        )
        result_dir.mkdir(parents=True)
        for offset, dataset in enumerate(("wikitext2", "c4")):
            (result_dir / f"results_{dataset}.json").write_text(
                json.dumps({"ppl": {dataset: base + offset}})
            )

    decision = runner._head_grouping_decision((1, 2))
    assert decision["group_size"] == 1
    assert len(decision["measurements"]) == 4


def test_campaign_decisions_fail_closed_without_measurements():
    campaign = CampaignConfig.from_toml(CAMPAIGN_CONFIG)
    runner = CampaignRunner(campaign, REPO_ROOT)
    with pytest.raises(FatalCampaignError):
        runner._setting_decision([], "learning_rate", 1e-3)
