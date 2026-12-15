from pathlib import Path
from types import SimpleNamespace

from aftermath_kv.campaign import llama2_short as campaign
from aftermath_kv.campaign import short_benchmarks as base


def test_plan_covers_requested_combinations_once():
    variants = [variant for group in campaign.PLAN.values() for variant in group]
    expected = {(method, ratio) for method in ("palu", "aftermath", "recalkv", "eigen")
                for ratio in (0.5, 0.6, 0.7, 0.9)} | {("baseline", None)}
    assert len(variants) == len(set(variants)) == 17
    assert set(variants) == expected
    assert sum(campaign.partition_plan(p)["evaluations"] for p in campaign.PLAN) == 85


def test_context_restores_original_campaign_and_rewrites_worker(tmp_path):
    original_configs = base.MODEL_CONFIGS
    original_command = base._command
    with campaign.campaign_context():
        command = base._command(tmp_path, base.Job(campaign.MODEL, "palu", None, "fit"))
        assert command[2] == "aftermath_kv.campaign.llama2_short"
        assert base.MATH_TASKS == ()
    assert base.MODEL_CONFIGS is original_configs
    assert base._command is original_command


def test_matched_data_revision_and_refinement(tmp_path):
    with campaign.campaign_context():
        for method in ("palu", "aftermath", "recalkv", "eigen"):
            config = base.experiment(tmp_path, campaign.MODEL, method, 0.7)
            assert config.model.model_id == "meta-llama/Llama-2-7b-hf"
            assert config.model.revision == "01c7f73d771dfac7d292323805ebc428287df4f9"
            assert config.seed == 1
            assert (config.calibration.num_samples, config.calibration.sequence_length) == (256, 1024)
            assert (config.update.num_samples, config.update.sequence_length) == (256, 2048)
            if method == "aftermath":
                options = config.method_options["palu"]
                assert options["finetune_learning_rate"] == 1e-5
                assert options["finetune_steps"] == 64
                assert options["finetune_batch_size"] == 4


def test_failed_build_does_not_stop_other_variants(tmp_path, monkeypatch):
    seen = []

    def execute(root, state, job, **kwargs):
        seen.append(job)
        return job.stage != "build" or job.ratio != 0.6

    monkeypatch.setattr(base, "_run_job", execute)
    monkeypatch.setattr(base, "_valid_result", lambda *args: False)
    monkeypatch.setattr(campaign.time, "sleep", lambda *args: None)
    with campaign.campaign_context():
        campaign.run(tmp_path, "huawei")
    assert any(job.ratio == 0.5 and job.stage == "evaluate" for job in seen)
    assert not any(job.ratio == 0.6 and job.stage == "evaluate" for job in seen)


def test_worker_resolves_scripts_from_repository(tmp_path, monkeypatch):
    captured = []
    context = SimpleNamespace(
        paths=SimpleNamespace(create=lambda: None),
        method=SimpleNamespace(handlers={"fit": lambda ctx: captured.append(ctx.repo_root)}),
    )
    monkeypatch.setattr(base, "create_context", lambda *args: context)
    args = SimpleNamespace(root=tmp_path, model=campaign.MODEL, method="palu", ratio=None, stage="fit")
    with campaign.campaign_context():
        campaign.run_worker(args)
    assert captured == [Path.cwd()]
    from aftermath_kv.paths import module_file, python_command
    assert module_file("aftermath_kv.commands.palu_pipeline").is_file()
    assert python_command("aftermath_kv.commands.palu_pipeline")[1:] == ["-m", "aftermath_kv.commands.palu_pipeline"]


def test_recalkv_recovery_only_runs_requested_method(tmp_path, monkeypatch):
    seen = []
    monkeypatch.setattr(base, "_run_job", lambda root, state, job, **kw: (seen.append(job) or True))
    monkeypatch.setattr(base, "_valid_result", lambda *args: True)
    with campaign.campaign_context():
        campaign.run(tmp_path, "rene1", method="recalkv")
    assert {job.method for job in seen} == {"recalkv"}
    assert len([job for job in seen if job.stage == "evaluate"]) == 20
