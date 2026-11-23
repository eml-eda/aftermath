from __future__ import annotations

import json
from pathlib import Path

import torch
from transformers import Qwen3Config, Qwen3ForCausalLM

from aftermath_kv.campaign.config import CampaignConfig
from aftermath_kv.campaign.engine import CampaignRunner
from aftermath_kv.cli import main
from aftermath_kv.config import ExperimentConfig
from aftermath_kv.decomposition.palu import allocate_uniform_ranks
from aftermath_kv.models.modeling_qwen3_palu import Qwen3PaluForCausalLM
from aftermath_kv.training.palu import finetune_decoder_outputs, palu_trainable_parameters

REPO_ROOT = Path(__file__).resolve().parents[1]
HYBRID_CONFIG = REPO_ROOT / "configs/campaigns/palu_learned_qr_hybrid_b200.toml"


def _tiny_config():
    config = Qwen3Config(
        vocab_size=64,
        hidden_size=64,
        intermediate_size=128,
        num_hidden_layers=2,
        num_attention_heads=4,
        num_key_value_heads=2,
        head_dim=16,
        attention_bias=False,
    )
    config._attn_implementation = "eager"
    return config


def _tiny_palu_config():
    return {
        "schema_version": 1,
        "method": "palu",
        "actual_ratio": 0.5,
        "head_group_size": 2,
        "layers": [{"k": [16], "v": [16]}, {"k": [16], "v": [16]}],
    }


def test_hybrid_dry_run_describes_controlled_matrix(capsys):
    main(["campaign", "hybrid", "--config", str(HYBRID_CONFIG), "--dry-run"])

    description = json.loads(capsys.readouterr().out)
    assert description["pipeline_tasks"] == 16
    assert description["expected_result_rows"] == 46
    assert description["methods"] == [
        "baseline",
        "direct_qr",
        "palu_fisher",
        "palu_fisher_finetuned",
        "palu_uniform",
        "palu_uniform_finetuned",
    ]


def test_uniform_palu_allocator_is_block_aligned():
    layers, actual = allocate_uniform_ranks(
        3,
        target_ratio=0.8,
        num_kv_heads=8,
        head_dim=128,
        group_size=4,
        block_size=8,
    )

    assert actual == 408 / 512
    assert len(layers) == 3
    assert all(layer.k == (408, 408) and layer.v == (408, 408) for layer in layers)


def test_generated_hybrid_palu_config_has_explicit_controls(tmp_path):
    campaign = CampaignConfig.from_toml(HYBRID_CONFIG)
    runner = CampaignRunner(campaign, REPO_ROOT)
    object.__setattr__(runner, "root", tmp_path)
    experiment = ExperimentConfig.from_toml(REPO_ROOT / "configs/models/qwen3-8b.toml")
    path = runner._generated_config(
        experiment,
        name="hybrid",
        method="palu",
        parameterization="unused",
        initialization="activation_svd",
        learning_rate=0.0,
        loss="layer_normalized",
        ratios=(0.8,),
        ranks=(1024, 816),
        seed=2,
        samples=8,
        sequence_length=128,
        group_size=4,
        palu_search="uniform",
        palu_decoder_finetune=True,
    )

    payload = path.read_text()
    assert 'search = "uniform"' in payload
    assert "decoder_finetune = true" in payload
    assert "finetune_learning_rate = 0.0003" in payload


def test_palu_decoder_finetune_runs_on_tiny_qwen(tmp_path):
    torch.manual_seed(0)
    config = _tiny_config()
    original = Qwen3ForCausalLM(config).eval()
    compressed = Qwen3PaluForCausalLM(config, palu_config=_tiny_palu_config()).eval()
    selected = palu_trainable_parameters(compressed.model.layers[0])

    selected_ids = {id(parameter) for parameter in selected}
    assert id(compressed.model.layers[0].self_attn.k_proj.up) in selected_ids
    assert id(compressed.model.layers[0].self_attn.v_proj.up) not in selected_ids

    loader = [(torch.tensor([[1, 2, 3, 4]]),), (torch.tensor([[5, 6, 7, 8]]),)]
    summary = finetune_decoder_outputs(
        original,
        compressed,
        loader,
        state_dir=tmp_path,
        target_ratio=0.5,
        num_samples=2,
        seed=2,
        device=torch.device("cpu"),
        steps=1,
        learning_rate=1e-4,
    )

    assert summary["num_layers"] == 2
    rows = [
        json.loads(line)
        for line in (tmp_path / "finetune_0.5.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 2
    assert all("candidate_loss" in row for row in rows)
    assert all("parameter_delta_norm" in row for row in rows)
    assert all(row["parameter_delta_norm"] > 0 for row in rows)


def test_palu_decoder_finetune_respects_layer_range(tmp_path):
    torch.manual_seed(0)
    config = _tiny_config()
    original = Qwen3ForCausalLM(config).eval()
    compressed = Qwen3PaluForCausalLM(config, palu_config=_tiny_palu_config()).eval()
    loader = [(torch.tensor([[1, 2, 3, 4]]),)]

    summary = finetune_decoder_outputs(
        original,
        compressed,
        loader,
        state_dir=tmp_path,
        target_ratio=0.5,
        num_samples=1,
        seed=2,
        device=torch.device("cpu"),
        steps=1,
        learning_rate=1e-4,
        start_layer=1,
        end_layer=2,
    )

    assert summary["num_layers"] == 1
    assert summary["start_layer"] == 1
    assert summary["end_layer"] == 2
    rows = [
        json.loads(line)
        for line in (tmp_path / "finetune_0.5.jsonl").read_text().splitlines()
    ]
    assert [row["layer"] for row in rows] == [1]
