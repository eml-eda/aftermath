from __future__ import annotations

import json
import shutil
from types import SimpleNamespace

import pytest
import torch
from safetensors.torch import save_file

from aftermath_kv.campaign.short_benchmarks import (
    MATH_TASKS,
    PARTITIONS,
    RATIOS,
    SHORT_TASKS,
    Job,
    _complete,
    _eval_identity,
    _expected,
    _model_weights,
    _result_paths,
    _run_job,
    _valid_build,
    _variants,
    experiment,
    report,
)
from aftermath_kv.campaign_controls import pause_math
from aftermath_kv.decomposition.palu import allocate_fisher_uniform_ranks
from aftermath_kv.evaluation.evaluate import bounded_generation_tokens
from aftermath_kv.runtime.loading import attention_head_dim, full_kv_rank


def test_evaluation_only_never_trains_or_runs_math(tmp_path, monkeypatch):
    from aftermath_kv.campaign import short_benchmarks as weekend_short

    jobs = []
    monkeypatch.setattr(weekend_short, "_valid_build", lambda *args: True)
    monkeypatch.setattr(weekend_short, "_run_job", lambda root, state, job, **kwargs: jobs.append(job))
    weekend_short.run(tmp_path, "rene1", evaluate_only=True, method="palu_plus_plus")
    assert len(jobs) == 50
    assert all(job.stage == "evaluate" and job.task in SHORT_TASKS for job in jobs)
    assert all(job.method == "palu_plus_plus" for job in jobs)


def test_evaluation_only_rejects_missing_checkpoint_before_launch(tmp_path, monkeypatch):
    from aftermath_kv.campaign import short_benchmarks as weekend_short

    monkeypatch.setattr(weekend_short, "_valid_build", lambda *args: False)
    with pytest.raises(RuntimeError, match="retained checkpoints"):
        weekend_short.run(tmp_path, "rene1", evaluate_only=True, method="palu_plus_plus")
    assert not (tmp_path / "partitions").exists()


def test_weekend_partition_covers_each_variant_once():
    variants = [variant for partition in PARTITIONS for variant in _variants(partition)]
    assert len(variants) == 84
    assert len(set(variants)) == 84
    assert len(variants) * (len(SHORT_TASKS) + len(MATH_TASKS)) == 588
    assert all(ratio in RATIOS or ratio is None for _, _, ratio in variants)


def test_paused_math_does_not_claim_task_or_launch_process(tmp_path, capsys):
    pause_math(tmp_path, "audit")
    job = Job("qwen3_8b", "baseline", None, "evaluate", "aime25")
    assert not _run_job(tmp_path, None, job, reserve_gib=0)
    assert "PAUSED" in capsys.readouterr().out


def test_refined_palu_uses_same_fit_state_and_one_seed(tmp_path):
    base = experiment(tmp_path, "qwen3_8b", "palu", 0.5)
    refined = experiment(tmp_path, "qwen3_8b", "palu_plus_plus", 0.5)
    assert base.seed == refined.seed == 1
    assert base.calibration.num_samples == refined.calibration.num_samples == 256
    assert refined.update.num_samples == 256
    assert refined.method_options["palu"]["shared_state_dir"] == str(
        tmp_path / "experiments" / "qwen3_8b-palu" / "palu" / "state"
    )
    assert refined.method_options["palu"]["finetune_steps"] == 50


def test_incomplete_sharded_model_is_not_a_checkpoint(tmp_path):
    model_dir = tmp_path / "model"
    model_dir.mkdir()
    (model_dir / "model.safetensors.index.json").write_text(json.dumps({
        "weight_map": {"a": "model-00001.safetensors", "b": "model-00002.safetensors"}
    }))
    save_file({"a": torch.ones(1)}, model_dir / "model-00001.safetensors")
    assert not _model_weights(model_dir)
    save_file({"b": torch.ones(1)}, model_dir / "model-00002.safetensors")
    assert _model_weights(model_dir)


@pytest.mark.parametrize("method", ["eigen", "palu", "recalkv"])
def test_phi_sidecar_checkpoint_is_valid_without_base_weights(tmp_path, method):
    (tmp_path / "config.json").write_text(json.dumps({"model_type": "phi3", "num_hidden_layers": 2}))
    (tmp_path / "artifact.json").write_text(json.dumps({
        "method": method, "model": {"id": "microsoft/phi-4", "revision": "pinned"},
    }))
    if method == "eigen":
        (tmp_path / "rank_config.json").write_text(json.dumps([[2, 2], [2, 2]]))
        keys = ("q_proj.weight", "k_proj_low.weight", "k_proj_up.weight", "v_proj_low.weight", "o_proj_up.weight")
    else:
        name = "recalkv_config.json" if method == "recalkv" else "palu_config.json"
        (tmp_path / name).write_text(json.dumps({"layers": [{"k": [2], "v": [2]}] * 2}))
        keys = ("q_proj.weight", "k_proj.down.weight", "k_proj.up", "v_proj.down.weight", "v_proj.up", "o_proj.weight")
    states = [{key: torch.ones(2, 2) for key in keys} for _ in range(2)]
    sidecar = tmp_path / "phi3_attention_state.pt"
    torch.save(states, sidecar)
    assert _model_weights(tmp_path)
    torch.save(states[:1], sidecar)
    assert not _model_weights(tmp_path)
    torch.save([{}, {}], sidecar)
    assert not _model_weights(tmp_path)
    sidecar.write_bytes(b"truncated archive")
    assert not _model_weights(tmp_path)


def test_result_marker_requires_matching_protocol(tmp_path):
    job = Job("qwen3_8b", "baseline", None, "evaluate", "piqa")
    result, meta = _result_paths(tmp_path, job.model, job.method, job.ratio, job.task)
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps({"lm_eval": {"piqa": {"acc,none": 0.5, "acc_norm,none": 0.6}}}))
    assert not _expected(tmp_path, job)
    _complete(tmp_path, job, 1.0)
    assert _expected(tmp_path, job)
    payload = json.loads(meta.read_text())
    payload["max_length"] = 16384
    meta.write_text(json.dumps(payload))
    assert not _expected(tmp_path, job)


def test_report_counts_valid_result(capsys, tmp_path):
    job = Job("qwen3_8b", "baseline", None, "evaluate", "piqa")
    result, _ = _result_paths(tmp_path, job.model, job.method, job.ratio, job.task)
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps({"lm_eval": {"piqa": {"acc,none": 0.5, "acc_norm,none": 0.6}}}))
    _complete(tmp_path, job, 1.0)
    report([tmp_path])
    captured = capsys.readouterr()
    assert '"completed": 1' in captured.err
    assert "qwen3_8b,baseline,baseline,1.0,piqa" in captured.out
    assert '"acc_norm,none",0.6' in captured.out


def test_report_accepts_copied_remote_result(capsys, tmp_path):
    source = tmp_path / "rene"
    copied = tmp_path / "copied"
    job = Job("qwen3_32b", "baseline", None, "evaluate", "aime25")
    result, _ = _result_paths(source, job.model, job.method, job.ratio, job.task)
    result.parent.mkdir(parents=True)
    result.write_text(json.dumps({"lm_eval": {"aime25": {"exact_match,none": 0.1}}}))
    _complete(source, job, 1.0)
    shutil.copytree(source / "reports", copied / "reports")
    report([copied])
    captured = capsys.readouterr()
    assert '"completed": 1' in captured.err
    assert "qwen3_32b,baseline,baseline,1.0,aime25" in captured.out


def test_math_total_context_cap():
    assert bounded_generation_tokens(100, 16384, 32768) == 16282
    assert bounded_generation_tokens(100, 16384, 256) == 256
    with pytest.raises(ValueError):
        bounded_generation_tokens(16382, 16384, 32768)


def test_qwen32_explicit_head_dimension_is_used():
    config = SimpleNamespace(hidden_size=5120, num_attention_heads=64,
                             num_key_value_heads=8, head_dim=128)
    assert attention_head_dim(config) == 128
    assert full_kv_rank(config) == 1024


def test_half_ratio_grouped_allocator_hits_budget():
    ranks, ratio = allocate_fisher_uniform_ranks(
        [{"k": 1.0, "v": 1.0} for _ in range(4)],
        target_ratio=0.5, num_kv_heads=8, head_dim=128,
        group_size=4, block_size=8,
    )
    assert len(ranks) == 4
    assert ratio == 0.5


def test_build_validation_does_not_accept_partial_model(tmp_path):
    assert not _valid_build(tmp_path, "qwen3_8b", "eigen", 0.5)
    identity = _eval_identity(tmp_path, "qwen3_8b", "eigen", 0.5, "aime25")
    assert identity["max_length"] == identity["math_total_tokens"] == 16384
