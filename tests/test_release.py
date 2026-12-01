"""Public-source invariants; these tests never download data or use a GPU."""

from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aftermath_kv import reproduce
from aftermath_kv.artifacts import sha256_file
from aftermath_kv.campaign.config import CampaignConfig
from aftermath_kv.campaign.engine import CampaignRunner
from aftermath_kv.campaign.state import CampaignState
from aftermath_kv.cli import main
from aftermath_kv.data.calibration import get_loaders
from aftermath_kv.data.evaluation import c4_window_spec
from aftermath_kv.data.prepare import token_identity, token_key
from aftermath_kv.paths import config_path, module_file, python_command
from aftermath_kv.reporting.paper import SHORT_TASKS, longbench_report, short_report


@pytest.mark.parametrize("model", ("qwen3_8b", "qwen3_14b", "qwen3_32b", "llama3_8b", "llama2_7b", "phi4_14b"))
def test_short_profiles_preserve_paired_parent_and_budget(model, tmp_path):
    jobs = reproduce.make_plan(config_path(f"paper/short/{model}.toml"), tmp_path)
    assert len({j.key for j in jobs}) == len(jobs)
    finished = set()
    for job in jobs:
        assert set(job.dependencies) <= finished
        finished.add(job.key)
        config = job.config
        assert config.seed in ({1, 2, 3} if model == "phi4_14b" else {1})
        assert config.model.revision and len(config.model.revision) == 40
        assert (config.calibration.num_samples, config.calibration.sequence_length) == (256, 1024)
        assert (config.update.num_samples, config.update.sequence_length, config.update.seed_offset) == (256, 2048, 10000)
        assert set(config.evaluation.tasks) <= set(SHORT_TASKS)
        assert config.evaluation.tasks
        if "aftermath" in job.key:
            options = config.options_for("palu")
            assert options["shared_state_dir"] == str(tmp_path / "experiments" / f"{model}-seed_{config.seed}-palu/palu/state")
            assert options["finetune_steps"] == (50 if model.startswith("qwen") else 64)
            assert options["finetune_learning_rate"] == (3e-4 if model.startswith("qwen") else 1e-5)
    assert not any(tmp_path.iterdir())  # planning is read-only


def test_refined_only_builds_parent_state_not_redundant_model(tmp_path):
    jobs = reproduce.make_plan(config_path("paper/short/qwen3_8b.toml"), tmp_path, ("aftermath",))
    assert any(j.key.endswith("palu-fit") for j in jobs)
    assert all("aftermath" in j.key for j in jobs if j.stage in {"build", "evaluate"})


@pytest.mark.parametrize("model", ("qwen3_8b", "qwen3_32b", "phi4_14b"))
def test_longbench_baseline_only(model, capsys):
    main(["campaign", "longbench", "--config", f"paper/longbench/{model}_baseline.toml", "--dry-run"])
    payload = json.loads(capsys.readouterr().out)
    assert payload["methods"] == ["baseline"]
    assert payload["build_tasks"] == 0
    assert payload["evaluation_tasks"] == 21


def test_module_entrypoints():
    for module in ("aftermath_kv.commands.main_training", "aftermath_kv.commands.palu_pipeline",
                   "aftermath_kv.evaluation.evaluate", "aftermath_kv.commands.recalkv_pipeline"):
        assert module_file(module).is_file()
        assert python_command(module, "--help") == [sys.executable, "-m", module, "--help"]


@pytest.mark.parametrize("module", (
    "aftermath_kv.evaluation.layer_preservation",
    "aftermath_kv.research.decoder_objective_ablation",
    "aftermath_kv.training.learned_qr",
))
def test_fresh_process_import_order(module, tmp_path):
    result = subprocess.run([sys.executable, "-c", f"import {module}"], cwd=tmp_path,
                            capture_output=True, text=True, timeout=60)
    assert result.returncode == 0, result.stderr


def test_c4_indices_are_small_text_resources():
    spec = c4_window_spec()
    assert len(spec["document_ids"]) == len(spec["token_offsets"]) == 256
    assert all(i >= 0 for i in spec["document_ids"] + spec["token_offsets"])


@pytest.mark.parametrize("env_name", ("AFTERMATH_DATA_DIR",))
def test_materialized_tokens_roundtrip_and_checksum(tmp_path, monkeypatch, env_name):
    identity = token_identity("wikitext2", 2, 1, 4, "tiny", "pinned")
    tokens = torch.arange(8).reshape(2, 4)
    path = tmp_path / f"{token_key(identity)}.pt"
    torch.save(tokens, path)
    manifest = {"records": [{"identity": identity, "file": path.name, "sha256": sha256_file(path),
                 "tokens_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest()}]}
    (tmp_path / "data_manifest.json").write_text(json.dumps(manifest))
    monkeypatch.setenv(env_name, str(tmp_path))
    loader, unused = get_loaders("wikitext2", 2, 1, 4, "tiny", revision="pinned")
    assert unused is None
    assert torch.equal(torch.cat([x for x, _ in loader]), tokens)
    assert torch.equal(loader[0][1], torch.tensor([[-100, -100, -100, 3]]))
    with pytest.raises(ValueError, match="match"):
        get_loaders("wikitext2", 2, 2, 4, "tiny", revision="pinned")
    torch.save(tokens + 1, path)
    with pytest.raises(ValueError, match="checksum"):
        get_loaders("wikitext2", 2, 1, 4, "tiny", revision="pinned")
    with pytest.raises(ValueError, match="checksum"):
        reproduce._input_identity()


@pytest.mark.parametrize("env_name", ("AFTERMATH_PPL_INPUTS",))
def test_resume_checks_parents_and_fixed_evaluation_data(tmp_path, monkeypatch, env_name):
    profile = config_path("paper/short/qwen3_8b.toml")
    config = reproduce.make_plan(profile, tmp_path)[0].config
    plan = [reproduce.Job("fit", config, "fit", ()),
            reproduce.Job("build", config, "build", ("fit",))]
    monkeypatch.setattr(reproduce, "make_plan", lambda *args: plan)
    monkeypatch.setattr(reproduce, "_outputs", lambda job: [tmp_path / f"{job.key}.result"])
    calls = []

    def fake_run(command, **kwargs):
        key = Path(command[command.index("--config") + 1]).stem
        calls.append(key)
        (tmp_path / f"{key}.result").write_text("valid result")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(reproduce.subprocess, "run", fake_run)
    fixed = tmp_path / "evaluation.pt"
    fixed.write_bytes(b"test inputs")
    monkeypatch.setenv(env_name, str(fixed))
    reproduce.run_short(profile, tmp_path)
    reproduce.run_short(profile, tmp_path)
    assert calls == ["fit", "build"]
    (tmp_path / "fit.result").unlink()
    reproduce.run_short(profile, tmp_path)
    assert calls == ["fit", "build", "fit", "build"]
    fixed.write_bytes(b"changed inputs")
    with pytest.raises(ValueError, match="changed"):
        reproduce.run_short(profile, tmp_path)


def _short_fixture(root, tasks=SHORT_TASKS, method="palu"):
    result = root / f"experiments/qwen3_8b-seed_1-{method}/palu/results/target_kv_ratio_0.7"
    result.mkdir(parents=True)
    for task in tasks:
        payload = {"evaluation": {"dtype": "float16", "max_length": 2048, "num_fewshot": 0},
                   "compression": {"ratio": .7000868056},
                   "ppl": {task: 7.5}, "lm_eval": {task: {"acc,none": .65, "acc_norm,none": .75}}}
        (result / f"results_{task}.json").write_text(json.dumps(payload))


def test_report_emits_csv_latex_and_rejects_duplicate_roots(tmp_path):
    _short_fixture(tmp_path / "input")
    output = tmp_path / "report"
    result = short_report([tmp_path / "input"], output)
    assert result["complete_rows"] == 1
    assert (output / "short_table.tex").is_file()
    assert (output / "short_summary.csv").is_file()
    assert not list(output.glob("*.pdf"))
    with pytest.raises(ValueError, match="Duplicate"):
        short_report([tmp_path / "input"] * 2, output)


def test_short_report_missing_task_is_not_complete(tmp_path):
    _short_fixture(tmp_path / "input", ("hellaswag",))
    result = short_report([tmp_path / "input"], tmp_path / "report")
    assert result["complete_rows"] == 0
    assert set(result["partial_rows"][0]["missing"]) == set(SHORT_TASKS) - {"hellaswag"}


def test_paper_table_uses_aftermath_label_without_changing_csv_ids(tmp_path):
    _short_fixture(tmp_path / "input", method="aftermath")
    output = tmp_path / "report"
    result = short_report([tmp_path / "input"], output)
    assert result["complete_rows"] == 1
    assert "AfterMath" in (output / "short_table.tex").read_text()
    assert "aftermath" in (output / "method_overview.csv").read_text()


def test_longbench_partial_coverage_has_no_macro_score(tmp_path):
    result = tmp_path / "input/reports/palu/longbench_qasper"
    result.mkdir(parents=True)
    (result / "results_longbench_qasper.json").write_text(json.dumps({
        "compression": {"ratio": .7}, "lm_eval": {"longbench_qasper": {"score,none": .4}}}))
    report = longbench_report([tmp_path / "input"], tmp_path / "report", "tiny")
    assert not report["complete"]
    assert report["groups"][0]["macro_score"] is None


def test_legacy_campaign_state_requires_explicit_migration(tmp_path):
    state = CampaignState(tmp_path / "state.sqlite3")
    try:
        assert state.source_identity() is None
        state.set_metadata("git_commit", "old-research-commit")
        with pytest.raises(ValueError, match="Legacy campaign"):
            state.source_identity()
        state.set_metadata("source_sha256", "current-source")
        assert state.source_identity() == "current-source"
    finally:
        state.close()


@pytest.mark.parametrize("branch", ("release/public-v1", None))
def test_preflight_has_no_private_branch_or_git_requirement(branch, tmp_path, monkeypatch):
    config = CampaignConfig.from_toml(config_path("paper/longbench/qwen3_8b_baseline.toml"))
    runner = CampaignRunner(config, tmp_path)
    monkeypatch.setattr(runner, "root", tmp_path)
    monkeypatch.setattr(runner, "_experiment", lambda _: None)
    monkeypatch.setattr("aftermath_kv.campaign.engine.shutil.disk_usage",
                        lambda _: SimpleNamespace(free=1024 * 2**30))

    def fake_git(*args):
        if branch is None:
            raise FileNotFoundError("Git unavailable")
        return {("branch", "--show-current"): branch, ("rev-parse", "HEAD"): "commit", ("status", "--short"): ""}[args]

    monkeypatch.setattr(runner, "_git", fake_git)
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    monkeypatch.setattr(torch.cuda, "get_device_name", lambda _: "mock only")
    monkeypatch.setattr(torch.cuda, "get_device_capability", lambda _: (0, 0))
    monkeypatch.setattr(torch.cuda, "synchronize", lambda _: None)
    monkeypatch.setattr(torch, "randn", lambda *args, **kwargs: torch.ones(32, 32))
    report = runner._preflight()
    assert report["branch"] == branch
    assert len(report["source_sha256"]) == 64
