"""Paper-specific metric, cohort, runtime-path and timing regressions, all CPU-only."""

import csv
import json
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from aftermath_kv.benchmarks.benchmark_shape_latency import cells, parse_args
from aftermath_kv.campaign.config import CampaignConfig
from aftermath_kv.campaign.ruler import _RulerConfig
from aftermath_kv.evaluation.metrics import short_metric
from aftermath_kv.evaluation.ruler import official_task_score, paired_examples
from aftermath_kv.paths import config_path
from aftermath_kv.reporting.paper import SHORT_TASKS, short_report
from aftermath_kv.reproduce import evaluation_protocols, make_plan
from aftermath_kv.research.decoder_objective_ablation import (
    downstream,
    load_tokens,
    order_for_layer,
    parent_calibration,
    tensor_hash,
)
from aftermath_kv.research.objective_controls import disjoint_windows, strict_gate


@pytest.mark.parametrize("task,expected", [("hellaswag", .4), ("mmlu", .4), ("piqa", .9)])
def test_exact_paper_accuracy(task, expected):
    assert short_metric({"lm_eval": {task: {"acc,none": .4, "acc_norm,none": .9}}}, task) == expected


def test_piqa_never_falls_back_to_raw_accuracy():
    assert short_metric({"lm_eval": {"piqa": {"acc,none": .4}}}, "piqa") is None


def results(root, seed=1, tasks=SHORT_TASKS, method="palu", dtype="float16"):
    experiment = f"tiny-seed_{seed}-{method}"
    output = root / "experiments" / experiment / "palu/results/target_kv_ratio_0.7"
    output.mkdir(parents=True)
    expected = {}
    for task in tasks:
        payload = {"evaluation": {"dtype": dtype, "max_length": 2048, "num_fewshot": 0},
                   "compression": {"ratio": .7}, "ppl": {task: 10. + seed},
                   "lm_eval": {task: {"acc,none": .4, "acc_norm,none": .9}}}
        (output / f"results_{task}.json").write_text(json.dumps(payload))
        expected[f"{experiment}/0.7/{task}"] = dtype
    return output, expected


def test_export_piqa_and_task_specific_seed_counts(tmp_path):
    root, expected = tmp_path / "input", {}
    for seed in (1, 2, 3):
        tasks = SHORT_TASKS if seed == 1 else tuple(t for t in SHORT_TASKS if t != "piqa")
        _, declared = results(root, seed, tasks)
        expected.update(declared)
    (root / "reproduction.json").write_text(json.dumps({"evaluation_protocols": expected}))
    metadata = short_report([root], tmp_path / "tables")
    row = next(csv.DictReader((tmp_path / "tables/short_summary.csv").open()))
    assert metadata["complete"]
    assert float(row["piqa_mean"]) == .9
    assert int(row["piqa_n"]) == 1 and int(row["hellaswag_n"]) == 3
    assert float(row["wikitext2_mean"]) == 12
    assert not list((tmp_path / "tables").glob("*.png"))


def test_missing_seed_is_explicitly_incomplete(tmp_path):
    root = tmp_path / "input"
    _, expected = results(root)
    expected.update({key.replace("seed_1", "seed_2"): value for key, value in expected.copy().items()})
    (root / "reproduction.json").write_text(json.dumps({"evaluation_protocols": expected}))
    metadata = short_report([root], tmp_path / "tables")
    assert not metadata["complete"]
    assert metadata["partial_rows"][0]["key"][2] == 2


def test_declared_precision_cannot_be_substituted(tmp_path):
    root = tmp_path / "input"
    output, expected = results(root)
    (root / "reproduction.json").write_text(json.dumps({"evaluation_protocols": expected}))
    path = output / "results_piqa.json"
    payload = json.loads(path.read_text())
    payload["evaluation"]["dtype"] = "bfloat16"
    path.write_text(json.dumps(payload))
    with pytest.raises(ValueError, match="Unregistered"):
        short_report([root], tmp_path / "tables")


def test_qwen32_precision_cells_are_explicit(tmp_path):
    jobs = make_plan(config_path("paper/short/qwen3_32b.toml"), tmp_path)
    protocols = evaluation_protocols(jobs)
    assert protocols["qwen3_32b-seed_1-palu/0.7/piqa"] == "bfloat16"
    assert protocols["qwen3_32b-seed_1-palu/0.7/hellaswag"] == "float16"
    assert protocols["qwen3_32b-seed_1-recalkv/0.9/hellaswag"] == "bfloat16"
    assert protocols["qwen3_32b-seed_1-recalkv/0.9/c4"] == "float16"


def test_phi_only_repeats_published_cells(tmp_path):
    jobs = make_plan(config_path("paper/short/phi4_14b.toml"), tmp_path)
    extra = [job for job in jobs if job.config.seed != 1]
    assert {job.config.seed for job in extra} == {2, 3}
    assert all(job.ratio != .5 and job.config.methods[0] in {"palu", "recalkv"} for job in extra)
    assert all("piqa" not in job.config.evaluation.tasks for job in extra)


def test_final_ruler_profile_and_pair_ids():
    path = config_path("paper/ruler/qwen3_32b.toml")
    config = CampaignConfig.from_toml(path)
    assert config.validation.target_ratios == (.7,)
    assert _RulerConfig(__import__("tomllib").loads(path.read_text())["ruler"]).samples == 100
    rows = [{"index": 52, "input": "a", "outputs": ["A"]},
            {"index": 52, "input": "b", "outputs": ["B"]}]
    normalized = paired_examples(rows)
    assert [row["index"] for row in normalized] == [0, 1]
    assert [row["official_index"] for row in normalized] == [52, 52]
    assert paired_examples(normalized) == normalized
    assert [row["input"] for row in normalized] == ["a", "b"]


def test_official_score_rounding_and_parity():
    rows = [{"prediction": "alpha", "references": ["alpha", "beta"]}] * 3
    scorer = SimpleNamespace(string_match_all=lambda p, r: 50., string_match_part=lambda p, r: 100.)
    assert official_task_score(rows, "niah_multivalue", scorer) == .5
    assert official_task_score(rows, "qa_1", scorer) == 1.
    scorer.string_match_all = lambda p, r: 49.99
    with pytest.raises(ValueError, match="parity"):
        official_task_score(rows, "niah_multivalue", scorer)


def test_fresh_windows_are_disjoint_from_all_original_occurrences():
    full = torch.arange(1000)
    original = full[100:110][None]
    windows, starts = disjoint_windows(full, [original], count=20, length=20, seed=2)
    assert len(starts) == len(set(starts)) == 20
    assert all(start + 20 <= 100 or start >= 110 for start in starts)
    assert all(abs(a - b) >= 20 for a in starts for b in starts if a != b)
    assert torch.equal(windows[0], full[starts[0]:starts[0]+20])
    with pytest.raises(ValueError, match="not found"):
        disjoint_windows(full, [torch.tensor([[-1, -2]])], count=1, length=2)


@pytest.mark.parametrize("initial,candidate,accepted", [(1., .9, True), (1., 1., False), (1., 2., False)])
def test_strict_gate(initial, candidate, accepted):
    assert strict_gate(initial, candidate) is accepted


def test_gate_rejects_nonfinite_and_schedule_matches_steps_tokens():
    with pytest.raises(ValueError, match="Nonfinite"):
        strict_gate(1., float("nan"))
    order = order_for_layer(0, seed=2, steps=64, batch_size=4)
    assert len(order) == len(set(order)) == 256
    assert order != order_for_layer(0, seed=3, steps=64, batch_size=4)


def test_fixed_bundle_checks_both_training_and_evaluation(tmp_path):
    tokens = {key: torch.arange(8)[None] for key in ("update", "calibration", "diagnostic", "wikitext2", "c4")}
    torch.save(tokens, tmp_path / "tokens.pt")
    torch.save({k: tokens[k] for k in ("wikitext2", "c4")}, tmp_path / "ppl_inputs.pt")
    (tmp_path / "data_manifest.json").write_text(json.dumps({"tokens": {
        k: {"sha256": tensor_hash(v)} for k, v in tokens.items()}}))
    assert torch.equal(load_tokens(tmp_path)["update"], tokens["update"])
    torch.save({"wikitext2": tokens["wikitext2"] + 1, "c4": tokens["c4"]}, tmp_path / "ppl_inputs.pt")
    with pytest.raises(ValueError, match="Downstream"):
        load_tokens(tmp_path)


def test_parent_calibration_provenance_is_not_assumed(tmp_path):
    parent = tmp_path / "palu/models/target_kv_ratio_0.7"
    parent.mkdir(parents=True)
    assert not parent_calibration(parent, 1)["verified"]
    manifest = parent.parents[1] / "run_manifest.json"
    manifest.write_text(json.dumps({"config": {"experiment": {"seed": 1}, "calibration": {
        "dataset": "wikitext2", "num_samples": 256, "sequence_length": 1024}}}))
    assert parent_calibration(parent, 1)["verified"]
    with pytest.raises(ValueError, match="calibration"):
        parent_calibration(parent, 2)


def test_one_failed_dataset_does_not_hide_the_other_perplexity(tmp_path, monkeypatch):
    (tmp_path / "resolved.json").write_text(json.dumps({"seed": 1, "cache_dir": "cache"}))

    def evaluate(command, **_kwargs):
        task = command[command.index("--tasks") + 1]
        output = Path(command[command.index("--output_path") + 1])
        if task == "wikitext2":
            (output / "results_wikitext2.json").write_text(json.dumps({"ppl": {"wikitext2": 7.}}))
        return SimpleNamespace(returncode=0 if task == "wikitext2" else 1)

    monkeypatch.setattr("subprocess.run", evaluate)
    result = downstream(tmp_path, "ungated", tmp_path / "checkpoint")
    assert result["status"] == "failed"
    assert result["ppl"] == {"wikitext2": 7.}
    assert result["datasets"]["c4"]["status"] == "failed"


def test_figure7_geometries_and_rope_are_native_and_explicit(tmp_path):
    source = tmp_path / "timing.json"
    ratios = [.3, .4, .5, .6, .7]
    source.write_text(json.dumps({
        "status": "succeeded", "ratios": ratios, "model": "Llama-2-7B", "layers": [0],
        "checks": [{"ratio": ratio, "layer": 0, "rank_k": 128, "rank_v": 128} for ratio in ratios],
    }))
    args = parse_args(["--paper-shapes", "--policies", "growing", "--output", str(tmp_path),
                       "--profile-sources", str(source)])
    grid = cells(args)
    assert len(grid) == 20
    models = {row["model"]: row for row in grid}
    assert models["Llama-2-13B"]["hidden_size"] == 5120
    assert models["Llama-3-70B"]["gqa_ratio"] == 8
    assert models["Llama-3-8B"]["rope_theta"] == 500000
    assert all(row["length"] == 16384 for row in grid)
    with pytest.raises(SystemExit):
        parse_args(["--paper-shapes", "--output", str(tmp_path)])


def test_no_renderer_dependency_or_flat_runtime_paths():
    import ast

    import aftermath_kv
    root = Path(aftermath_kv.__file__).parent
    for path in root.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(not name.name.startswith("matplotlib") for name in node.names)
            if isinstance(node, ast.ImportFrom):
                assert not (node.module or "").startswith("matplotlib")
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name) and node.func.id == "Path" and node.args:
                arg = node.args[0]
                assert not (isinstance(arg, ast.Constant) and isinstance(arg.value, str)
                            and arg.value.startswith("aftermath_kv.")), str(path)
