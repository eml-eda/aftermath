"""Fast coverage for ReCalKV's update-data covariance pass."""

from __future__ import annotations

from argparse import Namespace
from types import SimpleNamespace

import torch
from torch import nn

import aftermath_kv.commands.recalkv_pipeline as recalkv_pipeline


class _Attention(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.proj = nn.Identity()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.proj(hidden_states)


class _Layer(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.self_attn = _Attention()

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        return self.self_attn(hidden_states)


class _Backbone(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.layers = nn.ModuleList([_Layer()])

    def forward(self, input_ids: torch.Tensor, use_cache: bool = False) -> torch.Tensor:
        assert not use_cache
        return self.layers[0](input_ids)


class _CausalLM(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.config = SimpleNamespace(hidden_size=4)
        self.model = _Backbone()

    def forward(self, **_kwargs):
        raise AssertionError("Covariance collection must not materialize vocabulary logits")


def test_recalkv_update_covariance_uses_backbone_only(tmp_path, monkeypatch):
    model = _CausalLM()
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(recalkv_pipeline.AutoModelForCausalLM, "from_pretrained", lambda *a, **kw: model)
    monkeypatch.setattr(recalkv_pipeline, "projection_input_module", lambda attention: attention.proj)
    monkeypatch.setattr(
        recalkv_pipeline,
        "get_loaders",
        lambda *a, **kw: ([(torch.ones(1, 3, 4), None)], None),
    )
    args = Namespace(
        update_dataset="wikitext2",
        update_nsamples=1,
        update_seqlen=3,
        update_seed=10002,
        model="tiny",
        revision="pinned",
        cache_dir=str(tmp_path),
        state_dir=str(tmp_path),
        device="0",
    )

    recalkv_pipeline._collect_update_covariances(args)

    covariance = torch.load(tmp_path / "update_covariance/layer_0.pt", weights_only=True)
    torch.testing.assert_close(covariance, torch.ones(4, 4))
