"""Budget conservation and automatic screen/confirmation controls, without aftermath_kv.models."""

import copy
import json
from argparse import Namespace
from pathlib import Path
from types import SimpleNamespace

import pytest

from aftermath_kv.campaign import phi_allocation as campaign
from aftermath_kv.research.common import GROUPS
from aftermath_kv.research.phi_allocation import (
    allocation_profile,
    cache_dimensions,
    validate_allocation,
)


def fisher_profile():
    layers = [{"k": [448, 448], "v": [448, 448]} for _ in range(40)]
    for layer in layers[:10]:
        layer.update(k=[192, 192], v=[640, 640])
    for layer in layers[10:30]:
        layer["v"] = [480, 480]
    return {"method": "palu", "actual_ratio": 0.7, "requested_ratio": 0.7,
            "rank_block_size": 8, "head_group_size": 5, "layers": layers}


@pytest.mark.parametrize("name", ["fisher", "uniform", "early_k"])
def test_allocation_preserves_exact_cache_budget_and_source(name):
    source = fisher_profile()
    untouched = copy.deepcopy(source)
    result = allocation_profile(source, name)
    validate_allocation(result)
    assert cache_dimensions(result) == cache_dimensions(source) == 71680
    assert source == untouched
    assert not result["allocation_audit"]["uses_benchmark_labels"]
    if name == "uniform":
        assert all(layer[kind] == [448, 448] for layer in result["layers"] for kind in ("k", "v"))
    if name == "early_k":
        assert all(layer["k"] == [448, 448] for layer in result["layers"][:10])
        assert all(layer["v"] == old["v"] for layer, old in zip(result["layers"][:10], source["layers"][:10], strict=True))
        assert any(new["k"] != old["k"] for new, old in zip(result["layers"][10:], source["layers"][10:], strict=True))


def test_invalid_recorded_budget_and_unsupported_group_shapes_are_rejected():
    source = fisher_profile()
    source["actual_ratio"] = 0.8
    with pytest.raises(ValueError, match="ratio"):
        allocation_profile(source, "uniform")
    source = fisher_profile()
    source["layers"][0]["k"] = [8, 16]
    with pytest.raises(ValueError, match="equal ranks"):
        allocation_profile(source, "early_k")


@pytest.mark.parametrize("has_winner", [False, True])
def test_screen_gate_precedes_confirmation_resumes_and_cleans(tmp_path, monkeypatch, has_winner):
    prior, root = tmp_path / "prior", tmp_path / "study"
    probes = prior / "probes"
    profiles = {seed: {name: allocation_profile(fisher_profile(), name)
                       for name in ("fisher", "uniform", "early_k")} for seed in (1, 2, 3)}
    monkeypatch.setattr(campaign, "preflight", lambda args: (profiles, {"inputs": "test"}, probes, [1, 2, 3]))
    for name in ("palu", "old_recipe"):
        path = prior / "development" / name / "development.json"
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps({group: {"kl": 0.1, "nll": 2.0} for group in GROUPS}))
        for task in campaign.TASKS:
            result = prior / "evaluations" / name / f"results_{task}.json"
            result.parent.mkdir(parents=True, exist_ok=True)
            result.write_text(json.dumps({"ppl": {task: 5}, "lm_eval": {task: {"acc,none": 0.75}},
                                         "compression": {"ratio": 0.7},
                                         "evaluation": {"limit": None, "max_length": 2048, "num_fewshot": 0}}))
    calls = []

    def fake_run(command, **kwargs):
        calls.append(command[:])
        if "aftermath_kv.research.phi_preservation" in command:
            stage = command[command.index("aftermath_kv.research.phi_preservation") + 1]
            output = Path(command[command.index("--output-dir") + 1])
            output.mkdir(parents=True, exist_ok=True)
            if stage == "build":
                (output / "phi3_attention_state.pt").touch()
                rank_file = Path(command[command.index("--rank-config") + 1])
                built = json.loads(rank_file.read_text())
                assert cache_dimensions(built) == 71680
                variant = command[command.index("--variant") + 1]
                built["decoder_finetune"] = {"steps": 64 if variant == "old_recipe" else 0}
                (output / "palu_config.json").write_text(json.dumps(built))
            else:
                kl = 0.08 if has_winner and "early_k-refined" in output.name else 0.12
                (output / "development.json").write_text(json.dumps({
                    group: {"kl": kl, "nll": 2.0} for group in GROUPS
                }))
        else:
            assert has_winner
            decision = json.loads((root / "reports/selection.json").read_text())
            assert decision["winner_before_benchmarks"] == "early_k"
            assert not decision["benchmark_feedback_used"]
            task = command[command.index("--tasks") + 1]
            output = Path(command[command.index("--output_path") + 1])
            if (task == "piqa" and command[command.index("--batch_size") + 1] == "4"
                    and "seed_3" in output.parts and "early_k" in output.parts):
                kwargs["stdout"].write("torch.OutOfMemoryError: CUDA out of memory\n")
                return SimpleNamespace(returncode=1)
            output.mkdir(parents=True, exist_ok=True)
            (output / f"results_{task}.json").write_text(json.dumps({
                "ppl": {task: 4.9}, "lm_eval": {task: {"acc,none": 0.76}}, "compression": {"ratio": 0.7},
                "evaluation": {"limit": None, "max_length": 2048, "num_fewshot": 0},
            }))
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(campaign.subprocess, "run", fake_run)
    args = Namespace(root=root, prior=prior, state_root=tmp_path / "state", smoke=False,
                     dry_run=False, retain_models=False, resume_after_code_change=False)
    campaign.run(args)
    status = json.loads((root / "status.json").read_text())
    assert status["status"] == "complete"
    assert not status["failures"]
    assert status["confirmation_rows"] == (12 if has_winner else 0)
    assert status["confirmation_skipped_by_gate"] == (not has_winner)
    if has_winner:
        assert (root / "reports/paired_summary.csv").is_file()
        assert any("--batch_size" in cmd and cmd[cmd.index("--batch_size") + 1] == "2" for cmd in calls)
    assert not list((root / "models").glob("*/*/*/phi3_attention_state.pt"))
    count = len(calls)
    campaign.run(args)
    assert len(calls) == count
