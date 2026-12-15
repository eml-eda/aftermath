import hashlib
import json
from types import SimpleNamespace

import pytest

from aftermath_kv.campaign import eigen_epsilon as campaign
from aftermath_kv.campaign.state import CampaignState


def test_exactly_three_epsilons_per_model_and_ninety_evaluations(tmp_path):
    models = [model for group in campaign.PARTITIONS.values() for model in group]
    assert len(models) == len(set(models)) == 6
    assert sum(len(campaign.EPSILONS[m]) * len(campaign.base.SHORT_TASKS) for m in models) == 90
    assert campaign.EPSILONS["llama2_7b"] == (0.025, 0.07, 0.09)
    for model in models:
        for epsilon in campaign.EPSILONS[model]:
            config = campaign.configuration(tmp_path, model, epsilon)
            assert config.method_options == {"eigen": {"selection": "budget", "error_budgets": [epsilon]}}
            assert config.seed == 1
            assert config.model.revision
            assert (config.calibration.num_samples, config.calibration.sequence_length) == (256, 1024)
            assert config.evaluation.tasks == campaign.base.SHORT_TASKS
            assert config.evaluation.limit is None


def test_commands_preserve_interpreter_and_epsilon_semantics(tmp_path):
    command = campaign.command(tmp_path, "phi4_14b", 0.045, None)
    assert command[2] == "aftermath_kv.campaign.eigen_epsilon"
    assert command[-2:] == ["--epsilon", "0.045"]
    command = campaign.command(tmp_path, "phi4_14b", 0.045, "mmlu")
    assert command[1:3] == ["-m", "aftermath_kv.evaluation.evaluate"]
    assert command[command.index("--dtype") + 1] == "bfloat16"
    assert not any("target_kv_ratio" in value for value in command)


def test_qwen32_piqa_precision_override_does_not_change_training(tmp_path):
    config = campaign.configuration(tmp_path, "qwen3_32b", 0.045)
    assert config.model.dtype == "float16"
    for task, dtype in [("piqa", "bfloat16"), ("mmlu", "float16"), ("c4", "float16")]:
        command = campaign.command(tmp_path, "qwen3_32b", 0.045, task)
        assert command[command.index("--dtype") + 1] == dtype
    command = campaign.command(tmp_path, "qwen3_8b", 0.045, "piqa")
    assert command[command.index("--dtype") + 1] == "float16"


def test_child_imports_are_pinned_to_snapshot(tmp_path):
    import subprocess
    import sys

    context, _, _ = campaign.paths(tmp_path, "phi4_14b", 0.045)
    env = campaign.execution_environment(context)
    completed = subprocess.run(
        [sys.executable, "-c", "import aftermath_kv; print(aftermath_kv.__file__)"],
        cwd=tmp_path, env=env, check=True, capture_output=True, text=True)
    assert str(__import__("aftermath_kv").__file__) in completed.stdout


def test_checkpoint_reuse_does_not_retrain_or_rewrite_old_provenance(tmp_path, monkeypatch):
    previous = tmp_path / "old"
    previous.mkdir()
    manifest = previous / "launch.json"
    manifest.write_text(json.dumps({"code_sha256": "original-fit-source"}))
    original = manifest.read_bytes()
    monkeypatch.setattr(campaign, "valid_output", lambda root, *args: root == previous)
    monkeypatch.setattr(campaign.subprocess, "run", lambda *a, **k: pytest.fail("must not retrain"))
    root = tmp_path / "new"
    state = CampaignState(root / "state.sqlite3")
    try:
        assert campaign.run_job(root, state, "phi4_14b", 0.045, None, "new-code", previous)
        marker = json.loads(next((root / "tasks").glob("*/complete.json")).read_text())
        assert marker["inherited_fit"]["source_sha256"] == "original-fit-source"
        assert state.summary() == {"succeeded": 1}
        assert manifest.read_bytes() == original
        command = campaign.command(root, "phi4_14b", 0.045, "mmlu", previous)
        assert str(previous / "experiments") in command[command.index("--model_path") + 1]
    finally:
        state.close()


def test_adapter_records_original_decoder_selected_rank_profile(tmp_path, monkeypatch):
    from aftermath_kv.methods import eigen

    seen = []
    metadata = []
    monkeypatch.setattr(eigen, "write_model_metadata", lambda context, path: metadata.append(path))
    context, _, profile = campaign.paths(tmp_path, "llama2_7b", 0.025)
    context.run_python = lambda *args: seen.append(args)
    eigen.fit(context)
    assert len(seen) == 1
    assert seen[0][0] == "aftermath_kv.commands.main_training"
    assert seen[0][seen[0].index("--eigen_profile_report") + 1] == profile
    assert "--eigen_profile_only" not in seen[0]
    assert len(metadata) == 1


def test_failures_are_retried_and_recorded_not_raised(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 * 1024**3))
    seen = []

    def run(*args, **kwargs):
        seen.append(args)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(campaign.subprocess, "run", run)
    state = CampaignState(tmp_path / "state.sqlite3")
    try:
        assert not campaign.run_job(tmp_path, state, "llama2_7b", 0.025, None, "test")
        assert len(seen) == 2
        assert state.summary() == {"failed_recoverable": 1}
    finally:
        state.close()


def test_resume_skips_completed_output_with_matching_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(campaign.shutil, "disk_usage", lambda _: SimpleNamespace(free=100 * 1024**3))
    monkeypatch.setattr(campaign, "valid_output", lambda *args: True)
    seen = []
    monkeypatch.setattr(campaign.subprocess, "run", lambda *a, **k: (
        seen.append(a) or SimpleNamespace(returncode=0)))
    state = CampaignState(tmp_path / "state.sqlite3")
    try:
        assert campaign.run_job(tmp_path, state, "llama2_7b", 0.025, None, "test")
        assert campaign.run_job(tmp_path, state, "llama2_7b", 0.025, None, "test")
        assert len(seen) == 1
    finally:
        state.close()


@pytest.mark.parametrize("value", [float("nan"), float("inf")])
def test_nonfinite_results_rejected(tmp_path, value):
    path = tmp_path / "results.json"
    path.write_text(json.dumps({"ppl": {"wikitext2": value}}))
    with pytest.raises(ValueError, match="non-finite"):
        campaign.metrics(path, "wikitext2")


def calibrated_bundle(tmp_path):
    config = campaign.configuration(tmp_path, "llama2_7b", 0.045).to_dict()
    return {"schema_version": 1, "models": {"llama2_7b": {
        "calibration_configuration": config, "layers": 1, "full_cache_rank": 200,
        "numerical_source_sha256": {"aftermath_kv.commands.main_training": hashlib.sha256(
            __import__("aftermath_kv.paths", fromlist=["module_file"]).module_file("aftermath_kv.commands.main_training").read_bytes()).hexdigest()},
        "selection": [{"target_ratio": target, "epsilon": epsilon, "achieved_ratio": target,
                       "within_tolerance": True, "rank_config": [[rank, rank]]}
                      for target, epsilon, rank in [(0.9, 0.0116589767621, 90),
                                                    (0.75, 0.0251240358919, 75),
                                                    (0.6, 0.0465888136428, 60)]]}}}


def test_full_precision_calibrated_input_is_verified(tmp_path):
    bundle = calibrated_bundle(tmp_path)
    (tmp_path / "calibrated_selections.json").write_text(json.dumps(bundle))
    selected = campaign.load_calibrated_selections(tmp_path)
    assert selected["llama2_7b"]["selection"][0]["epsilon"] == 0.0116589767621
    bundle["models"]["llama2_7b"]["calibration_configuration"]["model"]["dtype"] = "bfloat16"
    (tmp_path / "calibrated_selections.json").write_text(json.dumps(bundle))
    with pytest.raises(ValueError, match="configuration changed"):
        campaign.load_calibrated_selections(tmp_path)


def test_export_requires_exact_calibrated_rank_profile(tmp_path, monkeypatch):
    entry = calibrated_bundle(tmp_path)["models"]
    monkeypatch.setattr(campaign, "CALIBRATED_SELECTIONS", entry)
    epsilon = entry["llama2_7b"]["selection"][0]["epsilon"]
    campaign.verify_calibrated_profile({"rank_config": [[90, 90]], "achieved_ratio": 0.9}, "llama2_7b", epsilon)
    with pytest.raises(ValueError, match="Evaluation is blocked"):
        campaign.verify_calibrated_profile({"rank_config": [[89, 91]], "achieved_ratio": 0.9}, "llama2_7b", epsilon)
    with pytest.raises(ValueError, match="Uncalibrated epsilon"):
        campaign.verify_calibrated_profile({}, "llama2_7b", 0.011659)
