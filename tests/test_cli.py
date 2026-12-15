import json
import subprocess
from dataclasses import replace

import pytest

from aftermath_kv import pipeline
from aftermath_kv.cli import build_parser, main
from aftermath_kv.config import ExperimentConfig
from aftermath_kv.paths import config_path, python_command
from aftermath_kv.registry import get_method


def test_campaign_parser_accepts_explicit_code_change_resume():
    args = build_parser().parse_args([
        "campaign", "run", "--config", "campaign.toml",
        "--resume-after-code-change",
    ])

    assert args.resume_after_code_change is True


def test_methods_command(capsys):
    main(["methods"])
    output = capsys.readouterr().out

    assert "baseline" in output
    assert "EigenAttention" in output
    assert "LearnedQR" in output


@pytest.fixture
def experiment(tmp_path):
    return replace(
        ExperimentConfig.from_toml(config_path("aftermath-qwen3-8b.toml")),
        name="execution", output_root=tmp_path / "artifacts",
        methods=("baseline",), stages=("evaluate",),
    )


@pytest.mark.parametrize("fails", (False, True))
def test_pipeline_executes_handler_and_records_outcome(experiment, monkeypatch, fails):
    calls = []

    def evaluate(context):
        calls.append(context)
        assert context.paths.results.is_dir()
        if fails:
            raise RuntimeError("evaluation failed")

    monkeypatch.setitem(get_method("baseline").handlers, "evaluate", evaluate)
    monkeypatch.setattr(pipeline.RunContext, "hardware_info", lambda self: {})
    if fails:
        with pytest.raises(RuntimeError, match="evaluation failed"):
            pipeline.run_pipeline(experiment)
    else:
        pipeline.run_pipeline(experiment)
    assert len(calls) == 1
    manifest = json.loads((calls[0].paths.root / "run_manifest.json").read_text())
    assert manifest["status"] == ("failed" if fails else "complete")


def test_context_executes_subprocess_and_propagates_failures(experiment, monkeypatch):
    calls = []

    def execute(command, **kwargs):
        calls.append((command, kwargs))
        raise subprocess.CalledProcessError(1, command)

    context = pipeline.create_context(experiment, "baseline")
    monkeypatch.setattr(pipeline.subprocess, "run", execute)
    with pytest.raises(subprocess.CalledProcessError):
        context.run_python("aftermath_kv.evaluation.evaluate", "--tasks", "wikitext2")
    assert calls == [(python_command("aftermath_kv.evaluation.evaluate", "--tasks", "wikitext2"),
                      {"cwd": context.repo_root, "env": context.environment(), "check": True})]


@pytest.mark.parametrize("command,stage", (("run", None), ("fit", "fit"), ("evaluate", "evaluate")))
def test_cli_dispatches_pipeline(command, stage, monkeypatch):
    calls = []
    monkeypatch.setattr("aftermath_kv.cli.run_pipeline", lambda config, **kwargs: calls.append(kwargs))
    main([command, "--config", "aftermath-qwen3-8b.toml"])
    assert calls == [{"selected_stage": stage, "selected_method": None}]


@pytest.mark.parametrize("action,module,function", (
    ("run", "engine", "CampaignRunner.run"),
    ("compare", "focused", "run_focused_comparison"),
    ("hybrid", "hybrid", "run_hybrid_comparison"),
    ("overview", "overview", "run_method_overview"),
    ("sota", "sota", "run_sota_comparison"),
    ("ruler", "ruler", "run_ruler_campaign"),
    ("longbench", "longbench", "run_longbench_campaign"),
    ("refinement-length", "refinement_length", "run_refinement_length_campaign"),
    ("phi-diagnostic", "phi_diagnostic", "run_phi_diagnostic_campaign"),
    ("matched", "matched_budget", "run_matched_budget"),
))
def test_cli_dispatches_campaigns(action, module, function, monkeypatch):
    calls = []
    monkeypatch.setattr(f"aftermath_kv.campaign.{module}.{function}",
                        lambda runner, **kwargs: calls.append(kwargs))
    command = ["campaign", action, "--config", "campaigns/learned_qr_simplification_b200.toml",
               "--resume-after-code-change"]
    expected = {"resume_after_code_change": True}
    if action == "matched":
        command.extend(("--matched-partition", "aftermath"))
        expected["partition"] = "aftermath"
    if action == "sota":
        command.extend(("--sota-method", "recalkv"))
        expected["method"] = "recalkv"
    main(command)
    assert calls == [expected]
