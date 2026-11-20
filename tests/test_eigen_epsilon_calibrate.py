import copy
import json
import logging
from types import SimpleNamespace

import pytest
import torch
from transformers import (
    LlamaConfig,
    LlamaForCausalLM,
    Phi3Config,
    Phi3ForCausalLM,
    Qwen3Config,
    Qwen3ForCausalLM,
)

from aftermath_kv.campaign.eigen_epsilon_calibrate import probe_command, replay, select_epsilons


def synthetic_curves():
    return {"status": "complete", "layers_expected": 1, "minimum_rank_guard": 0.45,
            "layers": [{"full_rank_k": 100, "full_rank_v": 100, "points": [
                {"rank_k": rank, "rank_v": rank, "rollback_rank_k": rank + 5,
                 "rollback_rank_v": rank + 5, "relative_decoder_output_error": (100 - rank) / 1000}
                for rank in range(95, 39, -5)]}]}


def test_selects_three_ratios_without_fixed_rank_override():
    selection = select_epsilons(synthetic_curves())
    assert selection["status"] == "selected"
    assert [point["achieved_ratio"] for point in selection["selection"]] == [0.9, 0.75, 0.6]
    assert not selection["uses_benchmark_metrics"]
    assert not selection["uses_uniform_ranks"]
    for point in selection["selection"]:
        assert replay(synthetic_curves(), point["epsilon"])["rank_config"] == point["rank_config"]


def test_original_first_crossing_and_guard_are_preserved():
    curve = synthetic_curves()
    assert replay(curve, 0.01)["rank_config"] == [[95, 95]]
    assert replay(curve, 100)["rank_config"] == [[50, 50]]
    curve["layers"][0]["points"][1]["relative_decoder_output_error"] = 0.5
    assert replay(curve, 0.1)["rank_config"] == [[95, 95]]


def test_incomplete_curves_and_unreachable_targets_are_not_silently_accepted():
    curves = synthetic_curves()
    curves["status"] = "running"
    with pytest.raises(ValueError, match="incomplete"):
        replay(curves, 0.02)
    curves["status"] = "complete"
    for point in curves["layers"][0]["points"]:
        point["rollback_rank_k"] = point["rollback_rank_v"] = 100
    assert select_epsilons(curves)["status"] == "unreachable"


def test_probes_use_full_calibration_but_never_export_or_evaluate(tmp_path):
    command = probe_command(tmp_path, "phi4_14b")
    assert "--eigen_profile_only" in command
    assert "--eigen_error_curve_report" in command
    assert "--save_dir" not in command
    assert command[command.index("--nsamples") + 1] == "256"
    assert command[command.index("--seqlen") + 1] == "1024"


@pytest.mark.parametrize("family", ["llama", "qwen", "phi3"])
def test_measured_curve_replay_matches_independent_original_runs(tmp_path, family):
    from aftermath_kv.decomposition.eigen_attn import _eigenattn_common

    torch.manual_seed(12)
    common = dict(vocab_size=64, hidden_size=32, intermediate_size=64,
                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2,
                  max_position_embeddings=64, pad_token_id=0, bos_token_id=1, eos_token_id=2)
    if family == "llama":
        model = LlamaForCausalLM(LlamaConfig(**common))
    elif family == "qwen":
        model = Qwen3ForCausalLM(Qwen3Config(**common, head_dim=8))
    else:
        model = Phi3ForCausalLM(Phi3Config(**common))
    model.eval()
    batches = [(torch.randint(3, 60, (1, 8)), None) for _ in range(2)]
    curve_path = tmp_path / "curve.json"

    def run(epsilon, curve=None):
        args = SimpleNamespace(nsamples=2, error_budget=epsilon,
                               eigen_attn_params={"threshold": 1.0},
                               eigen_error_curve_report=curve,
                               model="tiny", revision=None, seed=1)
        candidate = copy.deepcopy(model)
        lm = SimpleNamespace(model=candidate, device=torch.device("cpu"), seqlen=8)
        result = _eigenattn_common(lm, args, batches, logging.getLogger(__name__), family)
        return [[int(layer.self_attn.rank_kq), int(layer.self_attn.rank_v)] for layer in result.model.layers]

    run(0.02, curve_path)
    curves = json.loads(curve_path.read_text())
    assert curves["status"] == "complete"
    for epsilon in (0.005, 0.02, 0.1):
        assert replay(curves, epsilon)["rank_config"] == run(epsilon)
