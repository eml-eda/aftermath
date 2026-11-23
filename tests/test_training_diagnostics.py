from __future__ import annotations

import torch

from aftermath_kv.training.learned_qr import _tensor_outlier_stats


def test_outlier_stats_use_a_bounded_sample_and_exact_max():
    values = torch.arange(10_000, dtype=torch.float32)

    stats = _tensor_outlier_stats(values, sample_limit=127)

    assert stats["cache_stat_population_size"] == 10_000
    assert stats["cache_stat_sample_size"] <= 127
    assert stats["cache_abs_max"] == 9_999
    assert torch.isfinite(torch.tensor(stats["cache_abs_p99"]))
    assert torch.isfinite(torch.tensor(stats["cache_abs_p999"]))
