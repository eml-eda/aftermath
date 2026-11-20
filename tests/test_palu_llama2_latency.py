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
from aftermath_kv.reporting.plot_palu_llama2_latency import merge_reports, summarize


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
                for backend, duration in (("hf_eager", 4.), ("hf_sdpa", 1.), ("palu_plus_plus_triton", 2.)):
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


def test_plotter_outputs_two_baseline_figures(tmp_path):
    from aftermath_kv.reporting.plot_palu_llama2_latency import build

    report = {**report_fixture(), "warmups": 25, "repeats": 100}
    source = tmp_path / "results.json"
    source.write_text(json.dumps(report))
    build(source, tmp_path / "reports")
    assert len(list((tmp_path / "reports").glob("*.png"))) == 2
    assert len(list((tmp_path / "reports/controls").glob("*.png"))) == 2
    assert (tmp_path / "reports/summary.csv").is_file()
    assert "not full-model tokens/s" in (tmp_path / "reports/README.md").read_text()
    import csv

    with (tmp_path / "reports/summary.csv").open() as handle:
        assert {row["cache_policy"] for row in csv.DictReader(handle)} == {"growing"}
    with (tmp_path / "reports/controls/summary.csv").open() as handle:
        assert {row["cache_policy"] for row in csv.DictReader(handle)} == {"growing", "fixed"}


def test_plot_prefix_filter_preserves_raw_128k_evidence(tmp_path, monkeypatch):
    import aftermath_kv.reporting.plot_palu_llama2_latency as plotting

    report = {**report_fixture(), "warmups": 25, "repeats": 100, "lengths": [4096, 131072]}
    report["rows"] += [{**row, "length": 131072} for row in list(report["rows"])]
    source = tmp_path / "results.json"
    source.write_text(json.dumps(report))
    original = source.read_bytes()
    calls = []
    monkeypatch.setattr(plotting, "plot_latency", lambda report, rows, *args, **kwargs:
                        calls.append((report["lengths"], {row["prefix_length"] for row in rows})))
    plotting.build(source, tmp_path / "reports", lengths=[4096])
    assert calls == [([4096], {4096})] * 4
    assert source.read_bytes() == original
    with pytest.raises(ValueError, match="measured prefix lengths"):
        plotting.build(source, tmp_path / "bad", lengths=[16384])


def test_main_presentation_hides_90_percent_and_titles_but_preserves_raw(tmp_path, monkeypatch):
    import aftermath_kv.reporting.plot_palu_llama2_latency as plotting

    report = {**report_fixture(), "warmups": 25, "repeats": 100, "ratios": [.7, .9]}
    report["rows"] += [{**row, "ratio": .9} for row in list(report["rows"])]
    source = tmp_path / "results.json"
    source.write_text(json.dumps(report))
    raw = source.read_bytes()
    calls = []
    monkeypatch.setattr(plotting, "plot_latency", lambda report, rows, *args, **kwargs:
                        calls.append((report["ratios"], {row["retained_ratio"] for row in rows}, kwargs)))
    plotting.build(source, tmp_path / "reports")
    assert all(ratios == [.7] and measured == {.7} for ratios, measured, _ in calls)
    assert calls[0][2]["show_titles"] is False
    assert calls[2][2]["show_titles"] is False
    assert source.read_bytes() == raw


def test_clean_figure_has_no_titles_and_short_speedup_label(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    from aftermath_kv.reporting.plot_palu_llama2_latency import plot_latency

    checked = []

    def capture(fig, *args, **kwargs):
        assert not fig._suptitle
        assert all(axis.get_title() == "" and axis.get_ylabel() == "Speedup (×)" for axis in fig.axes)
        checked.append(True)

    monkeypatch.setattr(Figure, "savefig", capture)
    plot_latency({"ratios": [.5], "lengths": [4096]}, [], tmp_path / "clean.png",
                 "hf_eager", ("growing",), kind="bar", show_titles=False)
    assert checked == [True, True]  # Identical PNG and vector PDF.


@pytest.mark.parametrize("lengths", [[4096, 16384, 65536], [4096, 16384, 65536, 131072]])
def test_latency_plot_uses_retained_cache_axis_and_prompt_length_colors(tmp_path, monkeypatch, lengths):
    from matplotlib.axes import Axes

    from aftermath_kv.reporting.plot_palu_llama2_latency import plot_latency

    calls = []
    original = Axes.errorbar

    def capture(axis, x, y, **kwargs):
        calls.append((list(x), list(y), kwargs["label"], kwargs["color"]))
        return original(axis, x, y, **kwargs)

    monkeypatch.setattr(Axes, "errorbar", capture)
    report = {"ratios": [.9, .7, .6, .5, .3], "lengths": lengths}
    rows = [{"baseline": "hf_eager", "cache_policy": policy, "prefix_length": length,
             "retained_ratio": ratio, "speedup": 1 - ratio if policy == "growing" else 999,
             "speedup_round_sd": .01}
            for policy in ("growing", "fixed") for length in report["lengths"] for ratio in report["ratios"]]
    plot_latency(report, rows, tmp_path / "figure.png", "hf_eager", ("growing",))
    assert [call[2] for call in calls] == [f"{length / 1024:g}K" for length in lengths]
    assert len({call[3] for call in calls}) == len(lengths)
    for x, y, _, _ in calls:
        assert x == pytest.approx([30, 50, 60, 70, 90])
        assert y == pytest.approx([.7, .5, .4, .3, .1])


def test_30pct_uses_same_refinement_configuration(tmp_path):
    from aftermath_kv.campaign.llama2_short import campaign_context
    from aftermath_kv.campaign.short_benchmarks import experiment

    with campaign_context():
        new = experiment(tmp_path, "llama2_7b", "palu_plus_plus", .3)
        old = experiment(tmp_path, "llama2_7b", "palu_plus_plus", .5)
    assert new.calibration == old.calibration
    assert new.update == old.update
    assert new.method_options["palu"]["target_kv_ratios"] == [.3]
    assert {key: value for key, value in new.method_options["palu"].items()
            if key != "target_kv_ratios"} == {
                key: value for key, value in old.method_options["palu"].items()
                if key != "target_kv_ratios"}
    assert new.method_options["palu"]["finetune_steps"] == 64
    assert new.method_options["palu"]["finetune_learning_rate"] == 1e-5


def test_grouped_bars_use_real_values_and_retained_cache_group_centers(tmp_path, monkeypatch):
    from matplotlib.axes import Axes

    from aftermath_kv.reporting.plot_palu_llama2_latency import plot_latency

    calls = []
    original = Axes.bar

    def capture(axis, x, y, **kwargs):
        calls.append((list(x), list(y), kwargs["label"]))
        return original(axis, x, y, **kwargs)

    monkeypatch.setattr(Axes, "bar", capture)
    report = {"ratios": [.5, .3], "lengths": [4096, 16384, 65536, 131072]}
    rows = [{"baseline": "hf_eager", "cache_policy": "growing", "prefix_length": length,
             "retained_ratio": ratio, "speedup": .9 if ratio == .5 else 1.7,
             "speedup_round_sd": .01} for length in report["lengths"] for ratio in report["ratios"]]
    plot_latency(report, rows, tmp_path / "bars.png", "hf_eager", ("growing",), kind="bar")
    assert [call[2] for call in calls] == ["4K", "16K", "64K", "128K"]
    assert all(y == [1.7, .9] for _, y, _ in calls)
    assert [sum(call[0][i] for call in calls) / 4 for i in range(2)] == pytest.approx([30, 50])


def test_compact_bar_hatches_and_contours_preserve_measurements(tmp_path, monkeypatch):
    from matplotlib.figure import Figure

    from aftermath_kv.reporting.plot_palu_llama2_latency import plot_latency

    captured = []
    monkeypatch.setattr(Figure, "savefig", lambda fig, *a, **kw: captured.append(fig))
    report = {"ratios": [.3, .5], "lengths": [512, 4096, 16384]}
    rows = [{"baseline": "hf_sdpa", "cache_policy": "growing", "prefix_length": length,
             "retained_ratio": ratio, "speedup": 1.5 if ratio == .3 else .8,
             "speedup_round_sd": .01} for length in report["lengths"] for ratio in report["ratios"]]
    plot_latency(report, rows, tmp_path / "compact.png", "hf_sdpa", ("growing",),
                 kind="bar", show_titles=False)
    fig = captured[0]
    assert fig.get_figheight() < 3
    bars = fig.axes[0].patches
    assert [bar.get_height() for bar in bars] == [1.5, .8] * 3
    assert len({bar.get_hatch() for bar in bars}) == 3
    assert all(bar.get_hatch() == "//" and bar.get_hatch_linewidth() == .9 for bar in bars[-2:])
    assert all(bar.get_linewidth() == (1.35 if bar.get_height() > 1 else .45) for bar in bars)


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


def test_plot_selection_validates_selected_grid_after_disjoint_extensions(tmp_path, monkeypatch):
    from aftermath_kv.reporting import plot_palu_llama2_latency as plotting

    first = {**report_fixture(), "environment": {}, "warmups": 25, "repeats": 100}
    second = json.loads(json.dumps(first))
    second["lengths"], second["ratios"] = [1024], [.3]
    for row in second["rows"]:
        row.update(length=1024, ratio=.3)
    paths = [tmp_path / "first.json", tmp_path / "second.json"]
    for path, report in zip(paths, (first, second), strict=True):
        path.write_text(json.dumps(report))
    monkeypatch.setattr(plotting, "plot_latency", lambda *args, **kwargs: None)
    # The full union is not rectangular, but the requested subset is complete.
    plotting.build(paths[0], tmp_path / "plots", [paths[1]], [1024], (.7,))
    with pytest.raises(ValueError, match="Incomplete layer/round grid"):
        plotting.build(paths[0], tmp_path / "bad", [paths[1]], [1024, 4096], ())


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
