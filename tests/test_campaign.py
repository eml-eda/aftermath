from __future__ import annotations

import json
from pathlib import Path

import pytest

from aftermath_kv.campaign.config import CampaignConfig
from aftermath_kv.campaign.decisions import (
    select_end_to_end_parameterization,
    select_grouped_setting,
    select_parameterizations,
)
from aftermath_kv.campaign.engine import CampaignInterrupted, CampaignRunner
from aftermath_kv.campaign.state import CampaignState
from aftermath_kv.campaign.tasks import command_task

REPO_ROOT = Path(__file__).resolve().parents[1]
CAMPAIGN_CONFIG = REPO_ROOT / "configs/campaigns/learned_qr_simplification_b200.toml"


def test_checked_in_campaign_is_valid_and_dry_run_is_read_only(capsys):
    config = CampaignConfig.from_toml(CAMPAIGN_CONFIG)
    runner = CampaignRunner(config, REPO_ROOT)
    existed = config.root.exists()

    runner.run(dry_run=True)

    description = json.loads(capsys.readouterr().out)
    assert description["branch"] == "any (installed source is hash-pinned)"
    assert "qwen3_32b_optional" in description["later_stages"]
    assert description["screening_tasks"] > 0
    assert config.root.exists() is existed


def test_campaign_state_recovers_running_tasks(tmp_path):
    task = command_task(
        name="small",
        stage="test",
        command=("true",),
        repo_root=tmp_path,
        output_dir=tmp_path / "out",
    )
    state = CampaignState(tmp_path / "campaign.sqlite3")
    try:
        state.register_task(task)
        assert state.claim(task.task_id) == 1
        assert state.status(task.task_id) == "running"
        assert state.recover_running() == 1
        assert state.status(task.task_id) == "pending"
        assert state.claim(task.task_id) == 2
        state.finish(task.task_id, "succeeded", elapsed_seconds=1.25, return_code=0)
        assert state.summary() == {"succeeded": 1}
    finally:
        state.close()


def test_run_tasks_preserves_declared_order(tmp_path):
    config = CampaignConfig.from_toml(CAMPAIGN_CONFIG)
    runner = CampaignRunner(config, REPO_ROOT)
    object.__setattr__(runner, "root", tmp_path)
    tmp_path.mkdir(parents=True, exist_ok=True)
    tasks = [
        command_task(
            name=name,
            stage="order",
            command=("true",),
            repo_root=tmp_path,
            output_dir=tmp_path / name,
        )
        for name in ("z-first", "a-second")
    ]
    state = CampaignState(tmp_path / "campaign.sqlite3")
    try:
        runner._run_tasks(state, tasks)
        assert [row["name"] for row in state.tasks()] == ["z-first", "a-second"]
    finally:
        state.close()


def test_run_tasks_stops_before_claiming_work_after_interrupt(tmp_path):
    config = CampaignConfig.from_toml(CAMPAIGN_CONFIG)
    runner = CampaignRunner(config, REPO_ROOT)
    object.__setattr__(runner, "root", tmp_path)
    runner._stop_requested = True
    task = command_task(
        name="never-run",
        stage="interrupt",
        command=("true",),
        repo_root=tmp_path,
        output_dir=tmp_path / "never-run",
    )
    state = CampaignState(tmp_path / "campaign.sqlite3")
    try:
        with pytest.raises(CampaignInterrupted):
            runner._run_tasks(state, (task,))
        assert state.status(task.task_id) == "pending"
    finally:
        state.close()


def test_task_identity_changes_with_command_or_metadata(tmp_path):
    first = command_task(
        name="same",
        stage="test",
        command=("echo", "one"),
        repo_root=tmp_path,
        output_dir=tmp_path,
        metadata={"seed": 1},
    )
    second = command_task(
        name="same",
        stage="test",
        command=("echo", "two"),
        repo_root=tmp_path,
        output_dir=tmp_path,
        metadata={"seed": 1},
    )

    assert first.task_id != second.task_id


def test_parameterization_decision_prefers_simpler_near_tie():
    metrics = [
        {
            "parameterization": "mlp_qr",
            "best_loss": 0.100,
            "elapsed_seconds": 10.0,
            "condition_number": 1.0,
        },
        {
            "parameterization": "direct_qr",
            "best_loss": 0.101,
            "elapsed_seconds": 2.0,
            "condition_number": 1.0,
        },
    ]

    decision = select_parameterizations(metrics)

    assert decision["quality_winner"] == "mlp_qr"
    assert decision["simplicity_winner"] == "direct_qr"


def test_grouped_setting_uses_mean_with_fullest_coverage():
    metrics = [{"initialization": "stable", "best_loss": loss} for loss in (0.2, 0.3, 0.4)]
    metrics.append({"initialization": "lucky_one", "best_loss": 0.01})
    metrics.extend({"initialization": "better", "best_loss": loss} for loss in (0.1, 0.2, 0.3))

    decision = select_grouped_setting(metrics, "initialization")

    assert decision["winner"] == "better"
    assert decision["required_coverage"] == 3


def test_end_to_end_decision_requires_fullest_coverage_and_uses_geometric_mean():
    metrics = [
        {
            "parameterization": "direct_qr",
            "dataset": dataset,
            "ratio": ratio,
            "perplexity": perplexity,
        }
        for dataset, ratio, perplexity in (
            ("wikitext2", 0.9, 8.0),
            ("c4", 0.9, 10.0),
            ("wikitext2", 0.8, 12.0),
            ("c4", 0.8, 14.0),
        )
    ]
    metrics.extend(
        (
            {"parameterization": "mlp_qr", "dataset": "wikitext2", "ratio": 0.9, "perplexity": 1.0},
            {"parameterization": "untied", "dataset": "wikitext2", "ratio": 0.9, "perplexity": 9.0},
            {"parameterization": "untied", "dataset": "c4", "ratio": 0.9, "perplexity": 11.0},
            {
                "parameterization": "untied",
                "dataset": "wikitext2",
                "ratio": 0.8,
                "perplexity": 13.0,
            },
            {"parameterization": "untied", "dataset": "c4", "ratio": 0.8, "perplexity": 15.0},
        )
    )

    decision = select_end_to_end_parameterization(metrics)

    assert decision["winner"] == "direct_qr"
    assert decision["required_coverage"] == 4
