from types import SimpleNamespace

import torch
import torch.nn as nn

import aftermath_kv.evaluation.evaluate as evaluation
from aftermath_kv.cache.fake_quant_ppl import make_loader_args, setup_parser


def test_compression_stats_use_explicit_qwen_head_dimension():
    config = SimpleNamespace(
        num_hidden_layers=64,
        num_key_value_heads=8,
        num_attention_heads=64,
        hidden_size=5120,
        head_dim=128,
    )

    result = evaluation.compute_kv_compression_ratio("unused", "baseline", config=config)

    assert result["original_kv_dim"] == 1024


def test_ppl_forwards_requested_sequence_length(monkeypatch):
    requested_lengths = []

    def fake_loader(_name, _tokenizer, seqlen):
        requested_lengths.append(seqlen)
        return SimpleNamespace(input_ids=torch.tensor([[0, 1, 2, 3]]))

    class TinyModel(nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(use_cache=True)
            self.model = lambda tokens: (nn.functional.one_hot(tokens, num_classes=4).float(),)
            self.lm_head = nn.Identity()

    monkeypatch.setattr(evaluation, "get_eval_loaders", fake_loader)
    evaluation.evaluate_ppl(TinyModel(), object(), "wikitext2", "cpu", seqlen=4)

    assert requested_lengths == [4]


def test_fake_quant_loader_forwards_revision():
    args = setup_parser().parse_args(
        ["--learned_qr_model", "local-model", "--revision", "pinned-commit"]
    )
    loader_args = make_loader_args(args, "local-model", "learned_qr")
    assert loader_args.revision == "pinned-commit"


def test_fake_quant_loader_revision_defaults_to_none():
    args = setup_parser().parse_args(["--learned_qr_model", "local-model"])
    assert make_loader_args(args, "local-model", "learned_qr").revision is None
