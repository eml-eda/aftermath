import json
import tomllib
from pathlib import Path

import pytest
import torch

from aftermath_kv.campaign.cache_composition import (
    DEFAULT_CONFIG,
    atomic_json,
    experiment_payload,
    job_name,
    main,
    planned_jobs,
    toml_text,
    validate_checkpoint,
)
from aftermath_kv.config import ExperimentConfig
from aftermath_kv.training.cache_tail import load_tail, train_tail


@pytest.fixture
def settings():
    return tomllib.loads(DEFAULT_CONFIG.read_text())["study"]


def test_matrix(settings):
    ours = planned_jobs(settings, "palu_plus_plus", "all")
    theirs = planned_jobs(settings, "recalkv", "all")
    assert len(ours) == 70
    assert len(theirs) == 53
    assert len({job_name(spec) for spec in ours}) == 70
    assert len([x for x in theirs if x["kind"] == "ppl"]) == 18
    assert {x["bits"] for x in theirs if x["kind"] == "ppl"} == {3, 4, 16}
    assert len([x for x in theirs if x.get("mode") == "tiered"]) == 10


@pytest.mark.parametrize("method", ["palu_plus_plus", "recalkv"])
def test_pipeline_configuration(settings, tmp_path, method):
    payload = experiment_payload(settings, method, 0.5, tmp_path)
    path = tmp_path / "experiment.toml"
    path.write_text(toml_text(payload))
    parsed = ExperimentConfig.from_toml(path)
    assert parsed.seed == 1
    assert parsed.calibration.num_samples == 256
    assert parsed.update.sequence_length == 2048
    assert parsed.options_for(parsed.methods[0])["target_kv_ratios"] == [0.5]
    if method == "palu_plus_plus":
        assert parsed.options_for("palu")["decoder_finetune"]


def test_dry_run_does_not_create_root(tmp_path, settings, capsys):
    settings["output_root"] = str(tmp_path / "absent")
    path = tmp_path / "study.toml"
    path.write_text(toml_text({"study": settings}))
    main(["--config", str(path), "--method", "palu_plus_plus", "--dry-run"])
    result = json.loads(capsys.readouterr().out)
    assert result["evaluation_jobs"] == 70
    assert not Path(settings["output_root"]).exists()


def test_checkpoint_rejects_plain_palu(settings, tmp_path):
    model = tmp_path / "palu" / "models" / "target_kv_ratio_0.7"
    model.mkdir(parents=True)
    atomic_json(model / "artifact.json", {"method": "palu", "model": {
        "id": settings["model"], "revision": settings["revision"],
    }})
    payload = experiment_payload(settings, "palu_plus_plus", 0.7, tmp_path)
    payload["method"]["palu"]["decoder_finetune"] = False
    atomic_json(model.parent.parent / "run_manifest.json", {"config": payload})
    with pytest.raises(ValueError, match="recipe mismatch|decoder-refined"):
        validate_checkpoint(model, settings, "palu")


def test_tail_fit_save_reload_and_resume(tmp_path):
    from test_cache_composition import tiny

    model = tiny()
    before = {name: tensor.clone() for name, tensor in model.state_dict().items()}
    loader = [(torch.tensor([[1, 2, 3, 4, 5, 6]]), None),
              (torch.tensor([[2, 3, 4, 5, 6, 7]]), None)]
    metrics = train_tail(model, loader, loader, tmp_path, device=torch.device("cpu"),
                         calibration_samples=2, update_samples=2, steps=2)
    assert len(metrics) == 2
    assert all(torch.isfinite(torch.tensor(row["candidate_loss"])) for row in metrics)
    for name, value in model.state_dict().items():
        torch.testing.assert_close(value, before[name], rtol=0, atol=0)
    resumed = train_tail(model, loader, loader, tmp_path, device=torch.device("cpu"),
                         calibration_samples=2, update_samples=2, steps=2)
    assert metrics == resumed
    load_tail(model, tmp_path)
    assert all(hasattr(layer.self_attn, "tail_k") for layer in model.model.layers)


def test_failed_task_isolated_and_resume_skips_successes(settings, tmp_path, monkeypatch):
    import subprocess

    import aftermath_kv.campaign.cache_composition as campaign

    settings.update(output_root=str(tmp_path), ratios=[0.7], bits=[16], tasks=[], budgets=[])
    config = tmp_path / "study.toml"
    config.write_text(toml_text({"study": settings}))
    attempts = []
    first_failure = [True]

    def fake_run(command, log):
        attempts.append(command)
        if "--worker" in command:
            spec = json.loads(command[command.index("--spec") + 1])
            if spec.get("dataset") == "wikitext2" and first_failure[0]:
                first_failure[0] = False
                raise subprocess.CalledProcessError(1, command)
            path = Path(command[command.index("--result") + 1])
            atomic_json(path, {"spec": spec, "perplexity": 5.0, "effective_cache_ratio": 0.7})
        elif "build" in command:
            generated = Path(command[command.index("--config") + 1])
            payload = tomllib.loads(generated.read_text())
            parent = Path(payload["experiment"]["output_root"]) / "recalkv" / "recalkv"
            path = parent / "models" / "target_kv_ratio_0.7"
            path.mkdir(parents=True)
            (path / "model.safetensors").write_bytes(b"test fixture, not real weights")
            atomic_json(path / "artifact.json", {"method": "recalkv", "model": payload["model"],
                                                  "method_config": {"requested_ratio": 0.7}})
            atomic_json(parent / "run_manifest.json", {"config": payload})

    monkeypatch.setattr(campaign, "execute_logged", fake_run)
    args = ["--config", str(config), "--method", "recalkv", "--study", "quantization"]
    with pytest.raises(SystemExit):
        main(args)
    root = tmp_path / settings["name"] / "recalkv"
    status = json.loads((root / "status.json").read_text())
    assert status["status"] == "complete_with_failures"
    assert any("dataset_c4" in key and value == "succeeded" for key, value in status["tasks"].items())
    original_count = len(attempts)
    main(args)
    assert len(attempts) == original_count + 1
    assert json.loads((root / "status.json").read_text())["status"] == "complete"
    assert not (root / "experiments/recalkv/recalkv/models/target_kv_ratio_0.7").exists()
    main(args)
    assert len(attempts) == original_count + 1


def test_paired_interval():
    from aftermath_kv.reporting.plot_cache_composition import paired_interval

    result = paired_interval([2, 3, 4], [1, 2, 3], samples=32)
    assert result["mean_difference"] == 1
    assert result["ci95_low"] == result["ci95_high"] == 1


def test_report_tables_and_plots(tmp_path):
    import base64

    from aftermath_kv.reporting.plot_cache_composition import report

    for method in ("palu_plus_plus", "recalkv"):
        for mode in ("none", "evict", "tiered"):
            spec = {"kind": "longbench", "ratio": 0.7, "mode": mode,
                    "task": "longbench_qasper", **({"budget": 0.5} if mode != "none" else {})}
            directory = tmp_path / method / "tasks" / job_name(spec)
            atomic_json(directory / "result.json", {"spec": spec, "metrics": {"score": 0.5}})
            for index in range(2):
                atomic_json(directory / "samples" / f"{index:05d}.json", {
                    "index": index, "metrics": {"score": 0.5}, "elapsed_seconds": 1,
                    "peak_gpu_bytes": 1000, "native_prompt_cache_bytes": 100,
                    "cache_audit": {"0": {"prompt_cache_bytes": 50, "prompt_tokens": 8,
                                          "selected_mask_base64": base64.b64encode(b"\xff").decode()}},
                })
        spec = {"kind": "ppl", "ratio": 0.7, "bits": 4, "dataset": "wikitext2"}
        atomic_json(tmp_path / method / "tasks" / job_name(spec) / "result.json",
                    {"spec": spec, "perplexity": 6, "effective_cache_ratio": 0.2})
    output = report(tmp_path)
    assert (output / "longbench.csv").exists()
    assert (output / "paired_differences.csv").exists()
    assert (output / "token_selection.png").exists()
    assert (output / "aftermath_kv.cache.png").exists()
