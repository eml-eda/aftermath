"""Offline tests for pinned authors' source preparation."""

import hashlib
import io

import pytest

from aftermath_kv.benchmarks import benchmark_palu_author_control as control


def test_author_sources_are_pinned_and_not_patched(tmp_path, monkeypatch):
    content = b"# unchanged fixture\n"
    monkeypatch.setattr(control, "EXPECTED", {
        "abx_rope.py": hashlib.sha256(content).hexdigest(),
        "palu_attention.py": hashlib.sha256(content).hexdigest(),
    })
    urls = []

    def fetch(url, timeout):
        urls.append(url)
        assert timeout == 30
        assert control.REVISION in url
        return io.BytesIO(content)

    monkeypatch.setattr(control.urllib.request, "urlopen", fetch)
    provenance = control.fetch_sources(tmp_path)
    assert provenance["revision"] == control.REVISION
    assert len(urls) == 4
    assert (tmp_path / "abx_rope.py").read_bytes() == content
    control.fetch_sources(tmp_path)
    assert len(urls) == 4
    (tmp_path / "abx_rope.py").write_bytes(b"modified")
    with pytest.raises(ValueError, match="Unexpected upstream source"):
        control.fetch_sources(tmp_path)


def test_relative_error_identity():
    import torch

    x = torch.ones(3, 4)
    assert control.relative_l2(x, x) == 0


@pytest.mark.parametrize("rk,rv,expected", [(128, 384, 0.5), (64, 243, 0.2998046875),
                                          (64, 240, 0.296875)])
def test_rank_cache_accounting(rk, rv, expected):
    assert control.retained_ratio(rk, rv) == expected


@pytest.mark.parametrize("rk,rv", [(63, 243), (0, 240), (544, 240), (64, 0), (64, 513)])
def test_unsafe_upstream_ranks_rejected(rk, rv):
    with pytest.raises(ValueError, match="rank"):
        control.retained_ratio(rk, rv)


def test_author_factorization_precedes_half_cast():
    import copy

    import torch

    events = []

    def factory(config, layer_idx):
        assert layer_idx == 0
        return torch.nn.Linear(4, 4)

    class Authors:
        @staticmethod
        def from_attention(native, config):
            events.append("factorized")
            assert native.weight.device.type == "cpu"
            assert native.weight.dtype == torch.float32
            factor = torch.eye(4, dtype=torch.float32)
            # This reproduces the operation that failed with a half-cast source.
            torch.matmul(native.weight, factor)
            return copy.deepcopy(native)

    native, compressed = control.build_author_modules(factory, Authors, None, device="cpu")
    assert events == ["factorized"]
    assert native.weight.dtype == compressed.weight.dtype == torch.float16
    assert not native.training and not compressed.training
