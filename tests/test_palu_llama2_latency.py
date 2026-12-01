import json

import pytest
import torch
from safetensors.torch import save_file

from aftermath_kv.benchmarks.benchmark_palu_llama2_latency import (
    PrefixCache,
    attention_weights,
    safe_rank_source,
    weight_fingerprint,
)
from aftermath_kv.reporting.latency import merge_reports, summarize


def test_rank_tail_derivation_is_bounded_and_fail_closed():
    source = ("for _ in range(0, tl.cdiv(R, BLOCK_SIZE_R)):\n"
              "x = tl.load(X_ptrs)\nb_0 = tl.load(B_ptrs)\n"
              "b_1 = tl.load(B_ptrs + BLOCK_SIZE_D * stride_bd)\n"
              "tl.store(O_ptrs, abx[None, :])\n")
    code = safe_rank_source(source)
    assert code.count("rank_block * BLOCK_SIZE_R < R") == 3
    assert "offs_ls[None, :] < seq_len" in code
    with pytest.raises(ValueError):
        safe_rank_source(code)


def test_checkpoint_reader_extracts_only_selected_layer_across_shards(tmp_path):
    weights = {"model.layers.2.self_attn.k_proj.up": torch.ones(2, 3, 4),
               "model.layers.1.self_attn.k_proj.up": torch.zeros(2, 3, 4)}
    save_file(weights, tmp_path / "a.safetensors")
    second = {"model.layers.2.self_attn.q_proj.weight": torch.ones(4, 4)}
    save_file(second, tmp_path / "b.safetensors")
    (tmp_path / "model.safetensors.index.json").write_text(json.dumps({"weight_map": {
        **dict.fromkeys(weights, "a.safetensors"), **dict.fromkeys(second, "b.safetensors")}}))
    state = attention_weights(tmp_path, 2)
    assert set(state) == {"k_proj.up", "q_proj.weight"}
    original = weight_fingerprint(state)
    state["k_proj.up"][0, 0, 0] = 2
    assert weight_fingerprint(state) != original
    with pytest.raises(ValueError, match="No attention weights"):
        attention_weights(tmp_path, 0)


@pytest.mark.parametrize("policy", ["fixed", "growing"])
def test_prefix_cache_resets_and_preserves_prefix(policy):
    keys = torch.arange(24).reshape(1, 2, 3, 4).float()
    values = torch.ones(1, 2, 3, 8)
    cache = PrefixCache(keys, values, policy, 3)
    for i in range(3):
        k, v = cache.update(torch.ones(1, 2, 1, 4), torch.zeros(1, 2, 1, 8))
        torch.testing.assert_close(k[..., :3, :], keys)
        torch.testing.assert_close(v[..., :3, :], values)
        assert cache.length == (4 if policy == "fixed" else 4 + i)
    cache.reset()
    assert cache.length == 3


def report_fixture():
    rows = []
    for policy in ("fixed", "growing"):
        for layer in (0, 1):
            for round_id in range(3):
                for backend, duration in (("hf_eager", 4.), ("hf_sdpa", 1.), ("aftermath_triton", 2.)):
                    rows.append({"ratio": .7, "length": 4096, "policy": policy, "layer": layer,
                                 "round": round_id, "backend": backend, "mean_ms": duration,
                                 "finite": True})
    return {"status": "succeeded", "ratios": [.7], "lengths": [4096], "layers": [0, 1],
            "rounds": 3, "rows": rows}


def test_speedup_summary_preserves_baselines_and_policies():
    rows = summarize(report_fixture())
    assert len(rows) == 4
    assert {row["speedup"] for row in rows if row["baseline"] == "hf_eager"} == {2.}
    assert {row["speedup"] for row in rows if row["baseline"] == "hf_sdpa"} == {.5}












def test_30pct_uses_same_refinement_configuration(tmp_path):
    from aftermath_kv.campaign.llama2_short import campaign_context
    from aftermath_kv.campaign.short_benchmarks import experiment

    with campaign_context():
        new = experiment(tmp_path, "llama2_7b", "aftermath", .3)
        old = experiment(tmp_path, "llama2_7b", "aftermath", .5)
    assert new.calibration == old.calibration
    assert new.update == old.update
    assert new.method_options["palu"]["target_kv_ratios"] == [.3]
    assert {key: value for key, value in new.method_options["palu"].items()
            if key != "target_kv_ratios"} == {
                key: value for key, value in old.method_options["palu"].items()
                if key != "target_kv_ratios"}
    assert new.method_options["palu"]["finetune_steps"] == 64
    assert new.method_options["palu"]["finetune_learning_rate"] == 1e-5






@pytest.mark.parametrize("mismatch", [None, "overlap", "device", "harness_sha256", "kernel", "rounds"])
def test_merge_requires_matching_disjoint_protocols(tmp_path, mismatch):
    first = {**report_fixture(), "environment": {"device": "Blackwell", "harness_sha256": "abc"},
             "kernel": {"revision": "pinned"}}
    second = json.loads(json.dumps(first))
    second["ratios"] = [.3]
    for row in second["rows"]:
        row["ratio"] = .3
    if mismatch == "overlap":
        second["ratios"] = [.7]
        for row in second["rows"]:
            row["ratio"] = .7
    elif mismatch in {"device", "harness_sha256"}:
        second["environment"][mismatch] = "different"
    elif mismatch == "kernel":
        second["kernel"] = {"revision": "different"}
    elif mismatch == "rounds":
        second["rounds"] = 2
        second["rows"] = [row for row in second["rows"] if row["round"] < 2]
    paths = [tmp_path / "first.json", tmp_path / "second.json"]
    for path, report in zip(paths, (first, second), strict=True):
        path.write_text(json.dumps(report))
    if mismatch:
        with pytest.raises(ValueError):
            merge_reports(paths)
    else:
        merged = merge_reports(paths)
        assert merged["ratios"] == [.7, .3]
        assert len(summarize(merged)) == 8


@pytest.mark.parametrize("failure", [None, "weights", "incomplete_grid"])
def test_merge_can_extend_to_128k_without_changing_checkpoints(tmp_path, failure):
    first = {**report_fixture(), "environment": {}}
    for row in first["rows"]:
        row["weight_sha256"] = "same-trained-checkpoint"
    second = json.loads(json.dumps(first))
    second["lengths"] = [131072]
    for row in second["rows"]:
        row["length"] = 131072
        if failure == "weights":
            row["weight_sha256"] = "different-checkpoint"
        if failure == "incomplete_grid":
            row["ratio"] = .3
    if failure == "incomplete_grid":
        second["ratios"] = [.3]
    paths = [tmp_path / "first.json", tmp_path / "128k.json"]
    for path, report in zip(paths, (first, second), strict=True):
        path.write_text(json.dumps(report))
    if failure:
        with pytest.raises(ValueError):
            merge_reports(paths)
    else:
        merged = merge_reports(paths)
        assert merged["lengths"] == [4096, 131072]
        assert merged["ratios"] == [.7]
        assert len(summarize(merged)) == 8




@pytest.mark.parametrize("failure", ["status", "missing", "duplicate", "nonfinite"])
def test_speedup_summary_rejects_incomplete_evidence(failure):
    report = report_fixture()
    if failure == "status":
        report["status"] = "failed"
    elif failure == "missing":
        report["rows"].pop()
    elif failure == "duplicate":
        report["rows"].append(report["rows"][0])
    else:
        report["rows"][0]["mean_ms"] = float("nan")
    with pytest.raises(ValueError):
        summarize(report)
